# szz_lab

Repositório estruturado como um **uv workspace** dividido em duas partes principais, compartilhando as pastas de dados na raiz (`dataset/`, `repository/` e `results/`):

1. **`analysis/` (`szz-analysis`)** — ferramentas, métricas (RQ1/RQ2/RQ3) e Jupyter Notebooks para análise dos datasets e dos resultados experimentais.
2. **`app/` (`szz-agent`)** — projeto principal para carregamento dos datasets, clonagem bare + worktrees isoladas e execução de experimentos agênticos com **Claude Code** via **`claude-agent-sdk`**.

## Estrutura do Repositório

```text
szz_lab/
├── pyproject.toml                  # Raiz do uv workspace
├── dataset/                        # Datasets brutos (back_to_the_roots, vszz)
├── repository/                     # Clones bare e worktrees (gitignored)
├── results/                        # Predições JSON, trajetórias de tools e custos
├── analysis/                       # Parte 1: Análise de dados e avaliação (RQ1/RQ2/RQ3)
│   ├── pyproject.toml
│   ├── notebooks/
│   │   ├── 01_dataset_overview.ipynb
│   │   └── 02_experiment_analysis.ipynb
│   ├── src/szz_analysis/
│   │   ├── metrics.py
│   │   └── trajectory.py
│   └── tests/
└── app/                            # Parte 2: Projeto agêntico
    ├── pyproject.toml
    ├── src/
    │   ├── main.py
    │   ├── workspace.py
    │   ├── repository_pipeline.py
    │   ├── datasets/
    │   └── experiments/
    └── tests/
```

## Como usar

### Sincronizar o workspace
```bash
uv sync --all-packages
```

### 1. Preparar clones bare e worktrees
```bash
uv run szz-agent prepare --limit 5
```

### 2. Executar experimento com Claude Code (`claude-agent-sdk`)
Requer autenticação ativa no host (ex.: `ANTHROPIC_API_KEY`).
```bash
uv run szz-agent run --dataset back_to_the_roots --cve CVE-2017-2617 --run-id pilot_01 --max-budget-usd 0.50
```

### 3. Analisar resultados (RQ1, RQ2 e RQ3)
```bash
uv run jupyter lab analysis/notebooks
```

### 4. Rodar todos os testes automatizados
```bash
.venv/bin/python -m unittest discover -s app/tests -v
.venv/bin/python -m unittest discover -s analysis/tests -v
```
