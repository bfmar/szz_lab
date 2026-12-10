# szz_lab

Repositório estruturado como um **uv workspace** dividido em duas partes principais, compartilhando as pastas de dados na raiz (`dataset/`, `repository/` e `results/`):

1. **`analysis/` (`szz-analysis`)** — ferramentas, modelos Pydantic, estratégias de avaliação (RQ1/RQ2/RQ3) e Jupyter Notebooks para análise dos datasets e dos resultados experimentais.
2. **`app/` (`szz-agent`)** — aplicação modular (Arquitetura Hexagonal / Ports & Adapters) para carregamento extensível de datasets, clonagem bare + worktrees isoladas e execução de experimentos agênticos com **Claude Code** via **`claude-agent-sdk`**.

## Arquitetura & Design Patterns

```text
szz_lab/
├── pyproject.toml                       # Raiz do uv workspace
├── dataset/                             # Datasets brutos (back_to_the_roots, vszz)
├── repository/                          # Clones bare e worktrees (gitignored)
├── results/                             # Predições JSON, trajetórias de tools e custos
├── analysis/                            # Parte 1: Análise de dados e avaliação (RQ1/RQ2/RQ3)
│   ├── pyproject.toml
│   ├── notebooks/
│   │   ├── 01_dataset_overview.ipynb
│   │   └── 02_experiment_analysis.ipynb
│   ├── src/szz_analysis/
│   │   ├── models.py                    # Modelos Pydantic (PredictionRecord, EntryScore, AggregateMetrics)
│   │   ├── repository.py                # Repository Pattern (JsonRunRepository)
│   │   ├── scoring.py                   # Strategy Pattern (ExactShaScorer) + comparação multi-run
│   │   ├── trajectory.py                # Strategy Classifier configurável (CommandTaxonomy)
│   │   └── metrics.py                   # Facade compatível com notebooks existentes
│   └── tests/
└── app/                                 # Parte 2: Projeto agêntico (`szz_agent`)
    ├── pyproject.toml
    ├── src/szz_agent/
    │   ├── domain/                      # Modelos de domínio Pydantic, tipos reutilizáveis e URLs
    │   ├── ports/                       # Contratos/Portas Hexagonal (Protocols e ABCs)
    │   ├── datasets/                    # Loaders (Template Method), Enrichers (Chain of Responsibility) e DatasetRegistry
    │   ├── git/                         # GitPythonClient (Adapter), CommitResolutionStrategy e RepositoryPipeline
    │   ├── experiments/                 # PromptRegistry (Jinja2 + JSON Schema Pydantic), RunnerRegistry, JsonFileResultStore e ExperimentOrchestrator
    │   └── cli/                         # CLI em Click + OutputRenderer Strategy (Text / JSON)
    └── tests/
```

## Como usar

### Sincronizar o workspace
```bash
uv sync --all-packages
```

### 1. Listar datasets, prompts e runners registrados
```bash
uv run szz-agent list-datasets
uv run szz-agent list-prompts
uv run szz-agent list-runners
```

### 2. Preparar clones bare e worktrees
Por padrão, as worktrees são criadas com nomes anonimizados (`fix_<sha8>_<hash8>`) para evitar vazamento do `CVE-ID` e do nome do dataset no `cwd` do agente, com mapeamento reverso salvo em `repository/worktree_index.json` (use `--worktree-naming explicit` se quiser `<dataset>/<cve_id>`).
```bash
uv run szz-agent prepare --limit 5
```

### 3. Executar experimento agêntico (`claude_code` ou `antigravity`)
Com **Claude Code** (`claude-agent-sdk`, requer autenticação ativa no host, ex.: `ANTHROPIC_API_KEY`):
```bash
uv run szz-agent run --runner claude_code --dataset back_to_the_roots --cve CVE-2017-2617 --run-id pilot_01 --max-budget-usd 0.50
```
Com **Antigravity CLI** (`agy` autenticado no host; liste modelos com `agy models`):
```bash
uv run szz-agent run --runner antigravity --model gemini-4-neon-high --dataset back_to_the_roots --cve CVE-2017-2617 --run-id pilot_agy_01
```

### 4. Analisar resultados (RQ1, RQ2 e RQ3)
```bash
uv run jupyter lab analysis/notebooks
```

### 5. Rodar todos os testes automatizados
```bash
.venv/bin/python -m unittest discover -s app/tests -v
.venv/bin/python -m unittest discover -s analysis/tests -v
```
