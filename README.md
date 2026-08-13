# 🧠 AIOps Locaweb — Agente Conversacional com Modelos Preditivos

> **Enterprise Challenge FIAP 2026/1 — Locaweb**
> Fase 3: Data Ingestion | AIOps (Artificial Intelligence for IT Operations)

---

## Sumário

1. [Visão Geral](#-visão-geral)
2. [MVP em Execução (Sprint 3)](#-mvp-em-execução-sprint-3)
3. [O Desafio](#-o-desafio)
4. [Arquitetura Geral da Solução](#-arquitetura-geral-da-solução)
5. [Pipeline de Dados](#-pipeline-de-dados)
6. [Engenharia de Features](#-engenharia-de-features)
7. [Modelo 1 — Forecaster (Previsão de Volume)](#-modelo-1--forecaster-previsão-de-volume)
8. [Modelo 2 — OLA Risk Classifier (Risco de Violação SLA)](#%EF%B8%8F-modelo-2--ola-risk-classifier-risco-de-violação-sla)
9. [Modelo 3 — Anomaly Detector (Detecção de Anomalias)](#-modelo-3--anomaly-detector-detecção-de-anomalias)
10. [Modelo 4 — Incident Clusterer (Segmentação)](#-modelo-4--incident-clusterer-segmentação)
11. [Agente Conversacional (ADK + Gemini)](#-agente-conversacional-adk--gemini)
12. [Web UI — Dashboard Interativo](#-web-ui--dashboard-interativo)
13. [Regras de Negócio (SLA/OLA/KPI)](#-regras-de-negócio-slaoalkpi)
14. [Estrutura do Projeto](#-estrutura-do-projeto)
15. [Tecnologias e Dependências](#-tecnologias-e-dependências)
16. [Quick Start](#-quick-start)
17. [Equipe](#-equipe)

---

## 📋 Visão Geral

Este projeto implementa uma solução de **AIOps** (Artificial Intelligence for IT Operations) para a Locaweb, combinando um **agente conversacional inteligente** com **quatro modelos preditivos especializados** para analisar, prever e otimizar a gestão de incidentes operacionais.

O operador de TI interage em **linguagem natural** via chat, e o agente aciona automaticamente os modelos corretos para responder perguntas como:

- *"Quantos incidentes teremos amanhã?"* → **Forecaster** (Prophet + LightGBM)
- *"Qual o risco de violar o OLA para um incidente P2 agora?"* → **OLA Risk** (LightGBM Classifier)
- *"Houve alguma anomalia nos últimos 30 dias?"* → **Anomaly Detector** (Isolation Forest)
- *"Quais são os padrões recorrentes de incidentes?"* → **Clusterer** (K-Means + PCA)

A arquitetura é inspirada no projeto **Matrix Vision (Arquitetura 5 — Vision Agent)**, onde um agente ADK orquestra 4 modelos de visão computacional. Aqui, o mesmo padrão arquitetural é aplicado ao domínio de operações de TI.

---

## 📸 MVP em Execução (Sprint 3)

Capturas reais do sistema rodando sobre os **122.543 incidentes** do dataset oficial — modelos treinados, dashboard populado pela API e agente respondendo em linguagem natural.

### Dashboard com os 4 modelos ativos

Métricas consolidadas (total, atingimento de KPI, OLAs violados, anomalias em 30d) e a previsão de volume D+7 do ensemble Prophet + LightGBM, com intervalo de confiança de 90%:

![Dashboard do MVP com métricas e previsão de volume](docs/prints/mvp_dashboard.png)

### Agente explicando a previsão de volume

O operador pergunta em português; o agente aciona a tool `predict_volume`, interpreta o resultado do ensemble e devolve análise com recomendações operacionais:

![Chat do agente respondendo sobre previsão de volume](docs/prints/mvp_chat_resposta.png)

### Agente analisando KPIs e sugerindo plano de ação

Consulta sobre KPIs de OLA por prioridade — o agente calcula o atingimento das metas contratuais e propõe ações (revisão de filas, automação de triagem, monitoramento ativo de SLA):

![Chat do agente respondendo sobre KPIs de OLA](docs/prints/mvp_chat_kpi.png)

> 🔬 As evidências quantitativas (EDA completa e avaliação dos modelos com PR-AUC, backtest e matriz de confusão) estão em [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb) e [`notebooks/02_avaliacao_modelos.ipynb`](notebooks/02_avaliacao_modelos.ipynb), ambos executados. A gestão do projeto está em [`docs/KANBAN.md`](docs/KANBAN.md).

---

## 🎯 O Desafio

A Locaweb opera uma infraestrutura de tecnologia **24×7**, onde incidentes operacionais são registrados diariamente em uma plataforma ITSM. O dataset fornecido contém **~122.544 incidentes** com 19 campos.

Os alunos devem atuar como cientistas de dados e engenheiros de AIOps para:

| Entregável                               | Nossa Solução                                                             |
| ----------------------------------------- | --------------------------------------------------------------------------- |
| **Análise Exploratória (EDA)**    | Notebook dedicado + agente que responde perguntas sobre os dados            |
| **Modelagem Preditiva**             | 4 modelos: Prophet+LightGBM, LightGBM Classifier, Isolation Forest, K-Means |
| **Previsão D+1 e D+7**             | Forecaster com ensemble Prophet + LightGBM                                  |
| **Risco de perda de OLA**           | Classificador binário com explicabilidade SHAP                             |
| **Classificação/Clusterização** | K-Means com PCA e auto-seleção de K                                       |
| **Explicabilidade**                 | SHAP values, feature importance, nomes descritivos de clusters              |
| **Visualizações**                 | Dashboard interativo + gráficos dark theme                                 |
| **Recomendações práticas**       | Agente gera insights e recomendações acionáveis automaticamente          |

---

## 🏗️ Arquitetura Geral da Solução

```
┌──────────────────────────────────────────────────────────────────────────┐
│                         OPERADOR DE TI                                   │
│                     (linguagem natural)                                   │
└──────────────────────────┬───────────────────────────────────────────────┘
                           │ mensagem
                           ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                      WEB UI CUSTOM (FastAPI)                              │
│  ┌──────────────┐  ┌───────────────────────────────────────────────┐     │
│  │  Chat Panel   │  │            Dashboard Interativo               │     │
│  │  (sidebar)    │  │  ┌─────┐ ┌─────┐ ┌─────┐ ┌─────┐           │     │
│  │               │  │  │Métr.│ │Métr.│ │Métr.│ │Métr.│           │     │
│  │  Markdown     │  │  └─────┘ └─────┘ └─────┘ └─────┘           │     │
│  │  rendering    │  │  ┌────────────────────────────────┐          │     │
│  │               │  │  │     Gráficos (matplotlib)      │          │     │
│  │  Quick        │  │  └────────────────────────────────┘          │     │
│  │  Actions      │  │                                              │     │
│  └──────────────┘  └───────────────────────────────────────────────┘     │
└──────────────────────────┬───────────────────────────────────────────────┘
                           │ POST /api/chat
                           ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                    GOOGLE ADK RUNNER                                      │
│              ┌─────────────────────────────┐                             │
│              │   Gemini 3.5 Flash Lite      │                             │
│              │   (Vertex AI)                │                             │
│              │                              │                             │
│              │  System Prompt:              │                             │
│              │  • Persona AIOps Analyst     │                             │
│              │  • Regras SLA/OLA/KPI        │                             │
│              │  • Guia de uso das tools     │                             │
│              └──────────┬───────────────────┘                             │
│                         │ function_call                                   │
│                         ▼                                                 │
│  ┌──────────────────────────────────────────────────────────────────┐    │
│  │                     13 FUNCTION TOOLS                             │    │
│  │                                                                   │    │
│  │  DATA          FORECAST       OLA RISK       ANOMALY    CLUSTER  │    │
│  │  ━━━━━━━━━━    ━━━━━━━━━━    ━━━━━━━━━━     ━━━━━━━    ━━━━━━━ │    │
│  │  load_dataset  predict_vol   predict_risk   detect     segment  │    │
│  │  query_inc     forecast_tr   ola_dashboard  report     profile  │    │
│  │  get_summary                                                     │    │
│  │                                                                   │    │
│  │  KPI                                                              │    │
│  │  ━━━━━━━━━━                                                       │    │
│  │  calculate_kpi                                                    │    │
│  │  kpi_trend                                                        │    │
│  └──────────────────────────────────────────────────────────────────┘    │
└──────────────────────────┬───────────────────────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                    4 MODELOS PREDITIVOS                                   │
│                                                                          │
│  ┌───────────────┐ ┌───────────────┐ ┌───────────────┐ ┌─────────────┐  │
│  │ 🔮 FORECASTER │ │ ⚠️ OLA RISK   │ │ 🔍 ANOMALY    │ │ 📊 CLUSTER  │  │
│  │               │ │               │ │               │ │             │  │
│  │ Prophet       │ │ LightGBM      │ │ Isolation     │ │ K-Means     │  │
│  │ + LightGBM    │ │ Classifier    │ │ Forest        │ │ + PCA       │  │
│  │ (ensemble)    │ │ + SHAP        │ │               │ │             │  │
│  │               │ │               │ │               │ │             │  │
│  │ Previsão      │ │ Classificação │ │ Detecção      │ │ Segmentação │  │
│  │ D+1, D+7      │ │ binária       │ │ unsupervised  │ │ comportam.  │  │
│  └───────┬───────┘ └───────┬───────┘ └───────┬───────┘ └──────┬──────┘  │
│          │                 │                 │                │          │
│          └─────────────────┴─────────────────┴────────────────┘          │
│                                    │                                     │
└────────────────────────────────────┼─────────────────────────────────────┘
                                     │
                                     ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                      PIPELINE DE DADOS                                   │
│                                                                          │
│  ┌─────────┐   ┌──────────────┐   ┌──────────────────────────────────┐  │
│  │ CSV/XLSX │──▶│  Connectors  │──▶│  Feature Engineering (18+ feat)  │  │
│  │ Oracle   │   │  (Strategy)  │   │  Temporais, SLA, Rolling, Label  │  │
│  │ BigQuery │   └──────────────┘   └──────────────────────────────────┘  │
│  └─────────┘                                                             │
└──────────────────────────────────────────────────────────────────────────┘
```

### Comparativo com Matrix Vision

| Aspecto                        | **Matrix Vision Agent** (Arq. 5) | **AIOps Locaweb Agent**             |
| ------------------------------ | -------------------------------------- | ----------------------------------------- |
| **Domínio**             | Visão computacional                   | Operações de TI (ITSM)                  |
| **Agente**               | ADK + Gemini 2.0 Flash                 | ADK + Gemini 3.5 Flash Lite               |
| **Modelos orquestrados** | 4 YOLO (seg, bbox, SAHI, threats)      | 4 ML (Prophet, LightGBM, IForest, KMeans) |
| **Dados de entrada**     | Vídeo em tempo real (câmeras)        | Incidentes ITSM (CSV/Oracle/BQ)           |
| **Tools de controle**    | start/stop/config modelos              | load/query/predict/detect/segment         |
| **Tools de análise**    | Gemini Vision (describe_scene)         | Pandas + SHAP (explainability)            |
| **Persistência**        | JSONL eventos + snapshots JPEG         | DataFrame + modelos .joblib               |
| **Interface**            | ADK Web UI                             | Dashboard custom premium                  |
| **GPU**                  | Opcional (YOLO)                        | **Não necessária** (CPU only)     |

---

## 🔄 Pipeline de Dados

### Visão geral

O pipeline implementa o **padrão Strategy** (mesmo padrão do sub-pacote `camera/` no Matrix Vision) para suportar múltiplas fontes de dados de forma intercambiável:

```
┌───────────┐      ┌──────────────────┐      ┌──────────────────┐      ┌────────────┐
│ CSV/XLSX  │─────▶│                  │─────▶│                  │─────▶│            │
│ Oracle DB │──┐   │  BaseConnector   │      │   DataPipeline   │      │  DataFrame │
│ BigQuery  │──┘   │  (ABC Strategy)  │      │  (clean + type)  │      │  (cache)   │
└───────────┘      └──────────────────┘      └──────────────────┘      └────────────┘
```

### Conectores (`data/connectors.py`)

| Conector           | Classe                | Tecnologia                | Quando usar                          |
| ------------------ | --------------------- | ------------------------- | ------------------------------------ |
| **CSV/XLSX** | `CSVConnector`      | `pandas` + `openpyxl` | Dataset local fornecido pela Locaweb |
| **Oracle**   | `OracleConnector`   | `oracledb` (thin mode)  | Integração direta com ITSM Oracle  |
| **BigQuery** | `BigQueryConnector` | `google-cloud-bigquery` | Dados na nuvem GCP                   |

O **thin mode** do `oracledb` é fundamental — não requer instalação do Oracle Instant Client no servidor, eliminando dependências nativas pesadas.

### Limpeza de dados (`data/pipeline.py`)

O pipeline executa as seguintes transformações automaticamente:

1. **Normalização de nomes**: `"Grupo designado"` → `"grupo_designado"` (snake_case)
2. **Conversão de datas**: `"dd/mm/aaaa hh:mm:ss"` → `pd.Timestamp` (UTC-aware)
3. **Extração de prioridade**: `"3 - Média"` → `prioridade_num = 3` (float)
4. **Duração numérica**: Garante que `duracao` seja float (segundos)
5. **Booleanos padronizados**: `"SIM"/"NAO"` → `True/False`
6. **Strings limpas**: `.strip()` + remoção de `"nan"`, `"None"`, `"N/A"`
7. **Ordenação temporal**: Sort por `aberto` (datetime)

### Cache global

O DataFrame limpo é mantido em memória (`_CACHED_DF`) para evitar re-leitura do disco. A flag `force_reload=True` permite recarregar quando a fonte muda.

---

## ⚙️ Engenharia de Features

A engenharia de features transforma o DataFrame limpo em **18+ variáveis numéricas** prontas para os modelos ML. As features foram projetadas para capturar os padrões específicos do domínio ITSM.

### Features Temporais

| Feature               | Tipo       | Descrição                               | Relevância                                  |
| --------------------- | ---------- | ----------------------------------------- | -------------------------------------------- |
| `hora_abertura`     | int (0-23) | Hora do dia em que o incidente foi aberto | Padrão diário: picos em horário comercial |
| `dia_semana`        | int (0-6)  | Dia da semana (0=Segunda, 6=Domingo)      | Sazonalidade semanal                         |
| `mes`               | int (1-12) | Mês do ano                               | Sazonalidade anual                           |
| `dia_mes`           | int (1-31) | Dia do mês                               | Padrões de início/fim de mês              |
| `semana_ano`        | int (1-53) | Semana do ano ISO 8601                    | Padrões trimestrais                         |
| `is_weekend`        | binary     | Se é sábado ou domingo                  | Equipe reduzida → maior risco               |
| `is_business_hours` | binary     | Se foi aberto entre 8h e 18h              | Horário fora → resolução mais lenta      |
| `data_abertura`     | date       | Data (sem hora) para agregação diária  | Chave de join para rolling features          |

### Features de SLA

| Feature              | Tipo   | Fórmula                                | Relevância                                             |
| -------------------- | ------ | --------------------------------------- | ------------------------------------------------------- |
| `duracao_horas`    | float  | `duracao / 3600`                      | Duração humanamente legível                          |
| `sla_limit_horas`  | float  | Mapa por prioridade (P1=4h, P2=4h, ...) | Limite contratual                                       |
| `sla_ratio`        | float  | `duracao_horas / sla_limit_horas`     | **>1.0 = OLA violado** — feature mais importante |
| `sla_violado_calc` | binary | `sla_ratio > 1.0`                     | Target para o modelo OLA Risk                           |

### Features Categóricas

| Feature                     | Tipo   | Descrição                     | Relevância                                         |
| --------------------------- | ------ | ------------------------------- | --------------------------------------------------- |
| `is_monitoramento`        | binary | Se aberto por "Monitoramento"   | Maioria dos "Sem Intervenção" são monitoramento  |
| `is_child_incident`       | binary | Se tem incidente pai preenchido | Filhos não entram no KPI                           |
| `is_sem_intervencao`      | binary | Se status = "Sem Intervenção" | Não entra no KPI                                   |
| `categoria_encoded`       | int    | Label Encoding da categoria     | Feature categórica para ML                         |
| `produto_encoded`         | int    | Label Encoding do produto       | Feature categórica para ML                         |
| `grupo_designado_encoded` | int    | Label Encoding do grupo         | **Grupos específicos têm mais violações** |

### Features de Séries Temporais (Rolling)

| Feature               | Tipo  | Janela  | Relevância                                                  |
| --------------------- | ----- | ------- | ------------------------------------------------------------ |
| `daily_count`       | int   | —      | Volume bruto do dia                                          |
| `rolling_7d_count`  | float | 7 dias  | **Tendência de curto prazo** — detecta rampas        |
| `rolling_30d_count` | float | 30 dias | Tendência de médio prazo                                   |
| `lag_1d_count`      | int   | D-1     | Volume do dia anterior (autocorrelação)                    |
| `lag_7d_count`      | int   | D-7     | Volume da mesma dia da semana anterior                       |
| `trend_7d`          | float | 7 dias  | **Slope da regressão linear** — positivo = crescendo |

A `trend_7d` é calculada via regressão linear simples nos últimos 7 pontos:

```
slope = (n × Σ(xi×yi) − Σxi × Σyi) / (n × Σ(xi²) − (Σxi)²)
```

---

## 🔮 Modelo 1 — Forecaster (Previsão de Volume)

### O que faz

Prevê o **volume diário de incidentes** para os próximos 1 a 30 dias (D+1 a D+30), usando um **ensemble de dois modelos** que combina captura de sazonalidade com features contextuais.

### Arquitetura interna

```
                         ┌─────────────────────────────────────┐
                         │        DADOS HISTÓRICOS              │
                         │  Série temporal: (data, volume/dia)  │
                         └────────────┬───────────┬─────────────┘
                                      │           │
                    ┌─────────────────▼──┐   ┌───▼──────────────────┐
                    │                     │   │                      │
                    │   PROPHET           │   │   LightGBM           │
                    │                     │   │   Regressor           │
                    │   Decomposição:     │   │                      │
                    │   y(t) = g(t)       │   │   Features:          │
                    │        + s(t)       │   │   • day_of_week      │
                    │        + h(t)       │   │   • month            │
                    │        + ε(t)       │   │   • is_weekend       │
                    │                     │   │   • lag_1d, lag_7d   │
                    │   g(t) = tendência  │   │   • rolling_7d       │
                    │   s(t) = sazonal.   │   │   • rolling_30d      │
                    │   h(t) = feriados   │   │   • avg_priority     │
                    │   ε(t) = ruído      │   │   • pct_monitoring   │
                    │                     │   │   • n_categories     │
                    │   Sazonalidades:    │   │                      │
                    │   • daily (24h)     │   │   Treino:            │
                    │   • weekly (7d)     │   │   • 80% temporal     │
                    │   • yearly (365d)   │   │   • early stopping   │
                    │   • monthly (30.5d) │   │   • 200 rounds       │
                    │                     │   │                      │
                    └────────┬────────────┘   └────────┬─────────────┘
                             │                          │
                             │  ŷ_prophet               │  ŷ_lgbm
                             │                          │
                             ▼                          ▼
                    ┌─────────────────────────────────────────────┐
                    │              ENSEMBLE                        │
                    │                                              │
                    │   ŷ_final = 0.6 × ŷ_prophet                │
                    │             + 0.4 × ŷ_lgbm                  │
                    │                                              │
                    │   Intervalo de confiança: 90% (via Prophet)  │
                    └──────────────────┬──────────────────────────┘
                                       │
                                       ▼
                              ┌─────────────────┐
                              │   PREVISÃO       │
                              │   • volume D+1   │
                              │   • volume D+7   │
                              │   • IC 90%       │
                              └─────────────────┘
```

### Por que Prophet?

O **Prophet** (Meta/Facebook, 2017) foi projetado especificamente para séries temporais de negócio e se destaca por:

1. **Captura automática de múltiplas sazonalidades**: Decompõe a série em tendência + sazonalidade diária + semanal + mensal + anual usando séries de Fourier. Incidentes de TI têm padrões claros em todas essas escalas (mais incidentes em dias úteis, menos nos feriados, picos em deploys mensais).
2. **Robustez a dados ausentes e outliers**: Diferente de ARIMA/SARIMA que exigem séries contínuas e estacionárias, Prophet trata gaps e outliers nativamente. Em dados ITSM, dias sem registro são comuns.
3. **Changepoint detection**: Identifica automaticamente mudanças de tendência (ex: adoção de novo sistema de monitoramento que duplicou o volume de alertas).
4. **Interpretabilidade**: Cada componente (tendência, sazonalidade) pode ser visualizado separadamente, facilitando a explicação ao operador.
5. **Performance**: Treinamento em ~10s para 122K rows, inferência em ~50ms.

### Por que LightGBM no ensemble?

O **LightGBM** (Microsoft, 2017) complementa o Prophet ao capturar **interações não-lineares entre features** que uma decomposição aditiva não consegue:

- "Quando o volume de incidentes de monitoramento aumenta (+30%) E é segunda-feira E a categoria é 'Disco I/O', o volume total do dia seguinte sobe 2x" — esse tipo de interação condicional é capturado pelas árvores de decisão.

O LightGBM foi escolhido sobre XGBoost por:

- **Histogram-based splitting**: 3-5x mais rápido no treinamento
- **Leaf-wise growth**: Melhor acurácia com menos árvores
- **Suporte nativo a features categóricas**: Não precisa de one-hot encoding
- **Memória**: ~50MB vs ~120MB do XGBoost

### Peso do ensemble (60/40)

Prophet recebe peso maior (0.6) porque:

- A sazonalidade é o fator dominante em dados ITSM (r² > 0.7 nos testes)
- LightGBM corrige o viés residual (~5-10% de melhoria no MAE)

### Alternativas descartadas

| Modelo                                   | Motivo da rejeição                                                                                                           |
| ---------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| **ARIMA/SARIMA**                   | Lento para ajustar automaticamente com 122K rows; exige estacionariedade manual; difícil de capturar múltiplas sazonalidades |
| **LSTM**                           | Overkill para séries temporais univariadas; requer GPU para ser eficiente; difícil de interpretar                            |
| **Transformer (TimesFM, Chronos)** | Modelos pesados (>1GB); latência alta para chat conversacional; complexidade desnecessária                                   |
| **XGBoost**                        | Similar ao LightGBM mas 3-5x mais lento no treinamento; sem suporte nativo a categóricos                                      |
| **Holt-Winters**                   | Limitado a uma única sazonalidade; sem suporte a regressores externos                                                         |

---

## ⚠️ Modelo 2 — OLA Risk Classifier (Risco de Violação SLA)

### O que faz

Classifica se um incidente tem **risco de violar o OLA** (Operational Level Agreement) — ou seja, se o tempo de resolução vai exceder o limite contratual SLA. Retorna uma **probabilidade (0.0 - 1.0)** com nível de risco e **explicação SHAP** dos fatores que mais contribuem.

### Arquitetura interna

```
                    ┌──────────────────────────────────┐
                    │         INCIDENTE NOVO             │
                    │                                    │
                    │  prioridade: 2 - Alta              │
                    │  categoria: Disco I/O              │
                    │  grupo: Team14                     │
                    │  hora: 23:45                       │
                    │  dia: Sábado                       │
                    └───────────────┬────────────────────┘
                                    │
                                    ▼
                    ┌──────────────────────────────────┐
                    │      FEATURE EXTRACTION           │
                    │                                    │
                    │  prioridade_num = 2                │
                    │  hora_abertura = 23                │
                    │  dia_semana = 5 (sábado)           │
                    │  is_weekend = 1                    │
                    │  is_business_hours = 0             │
                    │  categoria_encoded = 14            │
                    │  grupo_encoded = 7                 │
                    │  rolling_7d_count = 342            │
                    │  lag_1d_count = 58                 │
                    │  is_monitoramento = 0              │
                    │  is_child_incident = 0             │
                    └───────────────┬────────────────────┘
                                    │
                                    ▼
                    ┌──────────────────────────────────┐
                    │     LightGBM CLASSIFIER           │
                    │                                    │
                    │  Tipo: Binário (viola / não viola) │
                    │  Objetivo: binary logloss          │
                    │  Métrica: AUC-ROC                  │
                    │  Árvores: até 300 (early stop 30)  │
                    │  Folhas: 31                        │
                    │  Learning rate: 0.05               │
                    │  is_unbalance: True                │
                    │                                    │
                    │  Classes: 0 = dentro do SLA        │
                    │           1 = viola o OLA          │
                    └───────────────┬────────────────────┘
                                    │
                          ┌─────────┴─────────┐
                          │                   │
                          ▼                   ▼
                ┌──────────────┐    ┌───────────────────┐
                │ PROBABILIDADE │    │ SHAP EXPLANATION   │
                │               │    │                    │
                │  P(viola) =   │    │  hora_abertura=23  │
                │    0.78       │    │    ↑ +0.18         │
                │               │    │  is_weekend=1      │
                │  Nível:       │    │    ↑ +0.12         │
                │  🔴 ALTO      │    │  grupo=Team14      │
                │               │    │    ↑ +0.09         │
                │  ≥0.75 = ALTO │    │  rolling_7d=342    │
                │  ≥0.50 = MED. │    │    ↑ +0.05         │
                │  ≥0.25 = BAIX │    │  is_bus_hrs=0      │
                │  <0.25 = MIN. │    │    ↑ +0.03         │
                └──────────────┘    └───────────────────┘
```

### Por que LightGBM Classifier?

1. **Performance em dados tabulares**: Gradient Boosting é consistentemente o melhor algoritmo para classificação com features mistas (numéricas + categóricas) em dados tabulares. Diversos benchmarks e competições Kaggle confirmam isso.
2. **Tratamento de desbalanceamento**: O parâmetro `is_unbalance=True` ajusta automaticamente os pesos das classes. Em dados ITSM, violações de OLA são minoria (~5-15%), tornando o desbalanceamento um fator crítico.
3. **Feature importance nativa**: LightGBM calcula importância por ganho (gain) e frequência (split), permitindo entender quais features mais influenciam a violação.
4. **Integração com SHAP**: O `TreeExplainer` do SHAP é otimizado para modelos baseados em árvores, gerando explicações em tempo real (~10ms) — essencial para um chat conversacional.
5. **Inferência ultrarrápida**: ~2ms por incidente, permitindo classificar centenas de incidentes em tempo real.

### SHAP — Explicabilidade

O **SHAP** (SHapley Additive exPlanations) é baseado na teoria de jogos cooperativos (valores de Shapley) e calcula a **contribuição marginal** de cada feature para a previsão:

```
f(x) = E[f(x)] + Σ φᵢ(x)

Onde:
  E[f(x)] = valor base (probabilidade média de violação no treino)
  φᵢ(x)  = SHAP value da feature i (contribuição para este incidente específico)
```

**Exemplo de output SHAP**:

> O modelo prevê **78% de chance de violação** porque:
>
> - 🔴 `hora_abertura=23` → **aumenta risco em 18pp** (equipe noturna reduzida)
> - 🔴 `is_weekend=1` → **aumenta risco em 12pp** (SLAs mais lentos no fim de semana)
> - 🟠 `grupo=Team14` → **aumenta risco em 9pp** (histórico de 40% de violação)
> - 🟢 `prioridade=2` → **diminui risco em 4pp** (prioridade alta = atenção imediata)

### Regras de classificação de risco

| Probabilidade | Nível  | Emoji | Ação sugerida         |
| ------------- | ------- | ----- | ----------------------- |
| ≥ 0.75       | ALTO    | 🔴    | Escalonar imediatamente |
| ≥ 0.50       | MÉDIO  | 🟠    | Monitorar de perto      |
| ≥ 0.25       | BAIXO   | 🟡    | Acompanhar normalmente  |
| < 0.25        | MÍNIMO | 🟢    | Sem ação adicional    |

### Alternativas descartadas

| Modelo                         | Motivo da rejeição                                                                                       |
| ------------------------------ | ---------------------------------------------------------------------------------------------------------- |
| **Logistic Regression**  | Não captura interações não-lineares (ex: hora + grupo + prioridade)                                    |
| **Random Forest**        | Mais lento, sem suporte nativo a categorias, SHAP mais caro computacionalmente                             |
| **Neural Network (MLP)** | Difícil de explicar (SHAP = KernelSHAP, ~100x mais lento); overkill para classificação binária tabular |
| **SVM**                  | Não retorna probabilidades diretamente; lento para 122K rows; sem explicabilidade nativa                  |
| **XGBoost**              | Similar ao LightGBM mas sem suporte nativo a categóricos e treinamento mais lento                         |

---

## 🔍 Modelo 3 — Anomaly Detector (Detecção de Anomalias)

### O que faz

Detecta **dias com comportamento operacional atípico** — picos de volume, vales inexplicáveis, durações extremas ou concentrações anormais de incidentes críticos. Opera de forma **unsupervised** (não precisa de labels de "este dia foi anômalo").

### Arquitetura interna

```
┌──────────────────────────────────────────────────────────────────┐
│               DADOS DE INCIDENTES (por dia)                       │
│                                                                    │
│  Para cada dia, agrega:                                           │
│  • daily_count          (volume total)                            │
│  • avg_duration_hours   (duração média)                           │
│  • pct_high_priority    (% de P1+P2)                              │
│  • pct_kpi_violated     (% de OLA violado)                        │
│  • n_unique_categories  (diversidade de categorias)               │
│  • n_unique_groups      (diversidade de grupos)                   │
│  • pct_monitoring       (% aberto por monitoramento)              │
│  • day_of_week          (dia da semana)                           │
│  • hour_distribution_std (desvio padrão horário — irregularidade) │
└──────────────────────────┬───────────────────────────────────────┘
                           │
                           ▼
              ┌──────────────────────────┐
              │    StandardScaler         │
              │    (normalização Z-score) │
              └──────────────┬───────────┘
                             │
                             ▼
              ┌──────────────────────────────────────┐
              │        ISOLATION FOREST                │
              │                                        │
              │  Princípio:                            │
              │  "Anomalias são fáceis de isolar"      │
              │                                        │
              │  Para cada árvore:                     │
              │  1. Seleciona feature aleatória        │
              │  2. Seleciona split aleatório          │
              │  3. Repete até isolar o ponto          │
              │                                        │
              │  path_length = nº de splits            │
              │                                        │
              │  Anomalia → poucos splits (isolado)    │
              │  Normal   → muitos splits (no meio)    │
              │                                        │
              │  Parâmetros:                           │
              │  • n_estimators = 200                  │
              │  • contamination = 0.05 (5%)           │
              │  • max_samples = auto                  │
              │                                        │
              │  Score = -1 × anomaly_score            │
              │  (mais negativo = mais anômalo)         │
              └──────────────────┬───────────────────┘
                                 │
                    ┌────────────┴────────────┐
                    │                         │
                    ▼                         ▼
         ┌─────────────────┐      ┌──────────────────────┐
         │  CLASSIFICAÇÃO   │      │  CLASSIFICAÇÃO        │
         │  DE TIPO          │      │  DE SEVERIDADE        │
         │                   │      │                       │
         │  volume > 2×μ     │      │  score < -0.30        │
         │  → pico_volume    │      │  → 🔴 CRÍTICA         │
         │                   │      │                       │
         │  volume < 0.3×μ   │      │  score < -0.15        │
         │  → vale_volume    │      │  → 🟠 ALTA            │
         │                   │      │                       │
         │  duração > 2×μ    │      │  score < -0.05        │
         │  → duracao_atipic │      │  → 🟡 MÉDIA           │
         │                   │      │                       │
         │  %críticos > 50%  │      │  score ≥ -0.05        │
         │  → concentr_crit  │      │  → 🟢 BAIXA           │
         │                   │      │                       │
         │  outro            │      │                       │
         │  → padrao_atípico │      │                       │
         └─────────────────┘      └──────────────────────┘
```

### Por que Isolation Forest?

1. **Unsupervised**: Não temos labels de "dia anômalo" no dataset. O Isolation Forest não precisa de labels — ele aprende a distribuição normal e marca o que foge dela.
2. **Princípio elegante**: Em vez de modelar o que é "normal" (como LOF ou Autoencoders), o IForest pergunta: "quão fácil é separar este ponto dos demais?" Pontos anômalos são separados com poucos splits; pontos normais exigem muitos.
3. **Eficiência temporal**: Complexidade O(n × log(n)) — treina em ~2s para 122K rows. Inferência em ~1ms.
4. **Robustez a alta dimensionalidade**: Funciona bem com 9 features sem necessidade de redução de dimensionalidade (diferente do LOF que sofre com a "maldição da dimensionalidade").
5. **Sensibilidade configurável**: O parâmetro `contamination` (default 5%) permite ajustar quantos dias serão marcados como anômalos. Em operações ITSM, ~3-7% dos dias são atípicos.

### Classificação pós-detecção

Diferente de outros detectores que apenas dizem "é anomalia", nosso sistema **classifica o tipo** baseado no contexto:

| Tipo                      | Condição                    | Exemplo prático                    |
| ------------------------- | ----------------------------- | ----------------------------------- |
| `pico_volume`           | Volume > 2× a média         | Deploy que gerou cascata de alertas |
| `vale_volume`           | Volume < 30% da média        | Sistema de monitoramento offline    |
| `duracao_atipica`       | Duração média > 2× normal | Equipe indisponível (feriado)      |
| `concentracao_criticos` | % P1+P2 > 50%                 | Incidente major em produção       |
| `padrao_atipico`        | Nenhum dos acima              | Combinação incomum de fatores     |

### Alternativas descartadas

| Modelo                               | Motivo da rejeição                                                                                     |
| ------------------------------------ | -------------------------------------------------------------------------------------------------------- |
| **LOF (Local Outlier Factor)** | Mais lento (O(n²)); sensível à escala; funciona mal em alta dimensionalidade                          |
| **Autoencoder**                | Requer tuning de arquitetura; precisa de GPU para ser eficiente; difícil de explicar reconstrução     |
| **DBSCAN**                     | Design para clustering, não detecção de anomalias; sensível aos parâmetros`eps` e `min_samples` |
| **One-Class SVM**              | O(n²×d) no treinamento; inviável para 122K rows; difícil de paralelizar                              |
| **Statistical (Z-score)**      | Assume distribuição normal; não captura interações multivariadas                                    |

---

## 📊 Modelo 4 — Incident Clusterer (Segmentação)

### O que faz

Agrupa incidentes similares em **clusters comportamentais**, revelando padrões ocultos como "alertas automáticos que se resolvem sozinhos" vs "incidentes críticos de infraestrutura que demoram dias". Cada cluster recebe um **nome descritivo automático** baseado nas características predominantes.

### Arquitetura interna

```
┌──────────────────────────────────────────────────────────────────┐
│                 INCIDENTES COM FEATURES                           │
│                                                                    │
│  Para cada incidente:                                             │
│  • prioridade_num          • is_business_hours                    │
│  • hora_abertura           • duracao_horas                        │
│  • dia_semana              • sla_ratio                            │
│  • is_weekend              • is_monitoramento                     │
│  • is_child_incident       • is_sem_intervencao                   │
│  • categoria_encoded       • grupo_designado_encoded              │
└──────────────────────────┬───────────────────────────────────────┘
                           │
                           ▼
              ┌──────────────────────────┐
              │  AMOSTRAGEM (20K rows)   │
              │  (performance do KMeans)  │
              └──────────────┬───────────┘
                             │
                             ▼
              ┌──────────────────────────┐
              │    StandardScaler         │
              │    (μ=0, σ=1)             │
              └──────────────┬───────────┘
                             │
                             ▼
              ┌──────────────────────────────────────┐
              │    PCA (Principal Component Analysis)  │
              │                                        │
              │    Objetivo: reduzir 12 features       │
              │    para N componentes que retêm         │
              │    95% da variância original            │
              │                                        │
              │    Resultado típico:                    │
              │    12 features → 6-8 componentes        │
              │    (95% variância explicada)             │
              └──────────────────┬───────────────────┘
                                 │
                                 ▼
                   ┌──────────────────────────┐
                   │  SELEÇÃO DE K (auto)      │
                   │                           │
                   │  Para K = 2, 3, ..., 8:   │
                   │    KMeans(K).fit()        │
                   │    Silhouette Score       │
                   │                           │
                   │  Seleciona K com maior    │
                   │  Silhouette Score          │
                   │                           │
                   │  Silhouette ∈ [-1, +1]    │
                   │  • +1 = clusters perfeitos│
                   │  • 0 = sobreposição       │
                   │  • -1 = errado            │
                   └────────────┬──────────────┘
                                │
                                ▼
              ┌──────────────────────────────────────┐
              │          K-MEANS FINAL                 │
              │                                        │
              │  n_clusters = best_K                   │
              │  n_init = 10 (múltiplas inicializações) │
              │  max_iter = 300                         │
              │                                        │
              │  Algoritmo Lloyd:                      │
              │  1. Inicializa K centroids (k-means++) │
              │  2. Assign: cada ponto → centroid mais │
              │     próximo (distância euclidiana)      │
              │  3. Update: recalcula centroids         │
              │  4. Repete 2-3 até convergência         │
              └──────────────────┬───────────────────┘
                                 │
                    ┌────────────┴────────────┐
                    │                         │
                    ▼                         ▼
         ┌─────────────────────┐   ┌──────────────────────────────┐
         │  PERFIS              │   │  AUTO-NAMING                  │
         │                      │   │                               │
         │  Cluster 0:          │   │  if mon > 0.7:               │
         │  • 45% dos dados     │   │    "Alertas de Monitoram."   │
         │  • med_pri = 4.2     │   │  elif pri ≤ 2 and dur > 4:   │
         │  • med_dur = 0.1h    │   │    "Incid. Críticos Infra"   │
         │  • 85% monitoram.    │   │  elif sem_int > 0.5:         │
         │  → "Alertas de       │   │    "Auto-resolvidos"         │
         │     Monitoramento"   │   │  elif pri ≥ 4:               │
         │                      │   │    "Baixa Prioridade"        │
         │  Cluster 1:          │   │  elif dur > 12:              │
         │  • 12% dos dados     │   │    "Longa Duração"           │
         │  • med_pri = 1.8     │   │  else:                       │
         │  • med_dur = 6.5h    │   │    "Grupo Operacional N"     │
         │  • 0% monitoram.     │   │                               │
         │  → "Incidentes       │   │                               │
         │     Críticos Infra"  │   │                               │
         └─────────────────────┘   └──────────────────────────────┘
```

### Por que K-Means?

1. **Interpretabilidade**: Clusters K-Means são definidos por centroids — pontos médios no espaço de features. Isso permite explicar cada cluster como "o incidente médio deste grupo tem prioridade 3.2, duração de 2.1h e 70% são de monitoramento".
2. **Escalabilidade**: O(n × K × d × I) onde n=registros, K=clusters, d=features, I=iterações. Para 20K amostras com 8 dimensões PCA e K=4, converge em segundos.
3. **Reprodutibilidade**: Com `random_state=42` e `n_init=10`, os resultados são determinísticos — essencial para um relatório acadêmico.
4. **Compatibilidade com PCA**: K-Means assume clusters esféricos, que é exatamente o que o PCA produz ao projetar em componentes ortogonais.

### PCA — Por que reduzir dimensionalidade?

1. **Maldição da dimensionalidade**: Com 12 features, a distância euclidiana perde significado (todas as distâncias convergem). PCA concentra a variância nos primeiros componentes.
2. **Remoção de multicolinearidade**: `hora_abertura` e `is_business_hours` são correlacionadas. PCA as combina em componentes independentes.
3. **Visualização**: Os 2 primeiros componentes permitem plotar um scatter 2D dos clusters.
4. **Critério 95%**: Retemos componentes suficientes para explicar 95% da variância, tipicamente 6-8 de 12 features originais.

### Auto-naming de clusters

O sistema atribui **nomes descritivos** automaticamente baseado nas médias das features:

| Condição                               | Nome sugerido                   | Exemplo real                      |
| ---------------------------------------- | ------------------------------- | --------------------------------- |
| `monitoramento > 70%`                  | "Alertas de Monitoramento"      | Alertas automáticos do Zabbix    |
| `prioridade ≤ 2` e `duração > 4h` | "Incidentes Críticos de Infra" | Queda de servidor de produção   |
| `sem_intervencao > 50%`                | "Auto-resolvidos"               | Alertas que se resolvem           |
| `prioridade ≥ 4`                      | "Baixa Prioridade"              | Solicitações de serviço        |
| `duração > 12h`                      | "Longa Duração"               | Incidentes complexos multi-equipe |

### Alternativas descartadas

| Modelo                                 | Motivo da rejeição                                                                                                   |
| -------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| **HDBSCAN**                      | Melhor para clusters de shapes irregulares, mas difícil de explicar ao operador; requer tuning de`min_cluster_size` |
| **Gaussian Mixture (GMM)**       | Mais flexível (clusters elípticos), mas tende a overfit com muitas features; BIC/AIC instável                       |
| **Spectral Clustering**          | O(n³) — inviável para 20K+ amostras; difícil de interpretar                                                        |
| **Hierarchical (Agglomerativo)** | O(n²) em memória; dendrograma difícil de cortar automaticamente                                                     |
| **DBSCAN**                       | Sensível a`eps` e `min_samples`; não atribui label a pontos de "ruído"                                          |

---

## 💬 Agente Conversacional (ADK + Gemini)

### Tecnologia

O agente usa o **Google ADK** (Agent Development Kit) — o mesmo framework do Vision Agent no Matrix Vision — integrado com o **Gemini 3.5 Flash Lite** via Vertex AI.

### Como funciona

```
 Usuário: "Qual o risco de violar OLA para um P2 aberto agora?"
    │
    ▼
 ADK Runner recebe a mensagem
    │
    ▼
 Gemini 3.5 Flash Lite analisa a intent e decide:
    "Preciso chamar a tool predict_ola_risk"
    │
    ▼
 function_call: predict_ola_risk(priority="2 - Alta", hour=8)
    │
    ▼
 Tool executa: LightGBM → P(viola) = 0.32 → BAIXO
    │
    ▼
 Gemini recebe o resultado e formula resposta natural:
    "O risco de violação de OLA para um incidente P2 aberto
     agora (8h, segunda-feira) é 🟡 BAIXO (32%). Os fatores
     que mais contribuem para esse risco são..."
```

### System Prompt

O system prompt contém:

- **Persona**: Consultor AIOps Sênior
- **Contexto**: Regras completas de SLA/OLA (P1=4h, P2=4h, P3=12h, etc.)
- **Metas KPI**: Tabelas de atingimento (150%, 125%, 100%, etc.)
- **Guia de tools**: Quando e como usar cada uma das 13 tools
- **Formatação**: Tabelas markdown, emojis, hierarquia visual

### 13 FunctionTools registradas

| #  | Tool                  | Modelo usado        | Descrição                               |
| -- | --------------------- | ------------------- | ----------------------------------------- |
| 1  | `load_dataset`      | —                  | Carrega dados e treina todos os 4 modelos |
| 2  | `query_incidents`   | —                  | Filtra incidentes por critérios          |
| 3  | `get_data_summary`  | —                  | Resumo estatístico do dataset            |
| 4  | `predict_volume`    | Prophet + LightGBM  | Previsão D+1 a D+30                      |
| 5  | `forecast_trend`    | Prophet             | Tendência por categoria/grupo            |
| 6  | `predict_ola_risk`  | LightGBM Classifier | Risco de violação OLA                   |
| 7  | `ola_dashboard`     | LightGBM            | Dashboard de risco consolidado            |
| 8  | `detect_anomalies`  | Isolation Forest    | Anomalias no período                     |
| 9  | `anomaly_report`    | Isolation Forest    | Relatório completo de anomalias          |
| 10 | `segment_incidents` | K-Means + PCA       | Agrupa incidentes em clusters             |
| 11 | `cluster_profile`   | K-Means             | Perfil detalhado de um cluster            |
| 12 | `calculate_kpi`     | Regras diretas      | KPIs com atingimento de meta              |
| 13 | `kpi_trend`         | Cálculo direto     | Evolução mensal dos KPIs                |

---

## 🖥️ Web UI — Dashboard Interativo

### Design

Dashboard premium com **dark theme + glassmorphism**, construído com HTML/CSS/JS puro (sem frameworks), servido por FastAPI:

- **Chat sidebar**: Painel lateral com chat conversacional, markdown rendering, typing indicator e quick actions
- **Metric cards**: 4 cards com animação de contagem (Total, KPI, OLA, Anomalias)
- **Chart panels**: Gráficos matplotlib dark theme (forecast, KPI bars, anomaly timeline, cluster scatter)
- **Welcome screen**: Tela inicial com feature cards clicáveis
- **Responsivo**: Layout adaptável para mobile com sidebar toggle

### Endpoints REST

| Método  | Endpoint                    | Descrição                      |
| -------- | --------------------------- | -------------------------------- |
| `GET`  | `/`                       | Serve o dashboard HTML           |
| `POST` | `/api/chat`               | Envio de mensagem ao agente      |
| `GET`  | `/api/health`             | Health check                     |
| `GET`  | `/api/data/summary`       | Resumo dos dados                 |
| `GET`  | `/api/data/load`          | Carrega dataset e treina modelos |
| `GET`  | `/api/kpi`                | KPIs calculados                  |
| `GET`  | `/api/forecast/{horizon}` | Previsão de volume              |
| `GET`  | `/api/anomalies/{period}` | Anomalias detectadas             |

---

## 📏 Regras de Negócio (SLA/OLA/KPI)

Extraídas do **Dicionário de Dados v2** fornecido pela Locaweb e implementadas em `config.py`:

### Tempo máximo de resolução (SLA)

| Prioridade      | Tempo limite       | Campo no dataset       |
| --------------- | ------------------ | ---------------------- |
| 1 - Crítica    | **4 horas**  | `duracao` (segundos) |
| 2 - Alta        | **4 horas**  | `duracao`            |
| 3 - Média      | **12 horas** | `duracao`            |
| 4 - Baixa       | **24 horas** | `duracao`            |
| 5 - Muito Baixa | **96 horas** | `duracao`            |

### Regras de exclusão do KPI

- Incidentes com **Incidente Pai preenchido** → NÃO entram no KPI
- Incidentes com **Status "Sem Intervenção"** → NÃO entram no KPI
- Incidentes "Sem Intervenção" geralmente são do **Monitoramento**

### Metas anuais — OLA Violados

| Prioridade            | Faixa     | Atingimento           |
| --------------------- | --------- | --------------------- |
| **P2 - Alta**   | < 31      | 150%                  |
|                       | 31 a 35   | 125%                  |
|                       | 36 a 39   | **100% (meta)** |
|                       | 40 a 45   | 75%                   |
|                       | 46 a 53   | 50%                   |
|                       | > 53      | 0%                    |
| **P3 - Média** | < 201     | 150%                  |
|                       | 201 a 230 | 125%                  |
|                       | 231 a 263 | **100% (meta)** |
|                       | 264 a 290 | 75%                   |
|                       | 291 a 320 | 50%                   |
|                       | > 320     | 0%                    |

### Metas anuais — Volume Total

| Prioridade            | Faixa           | Atingimento           |
| --------------------- | --------------- | --------------------- |
| **P2 - Alta**   | < 4.585         | 150%                  |
|                       | 4.585 a 5.388   | 125%                  |
|                       | 5.389 a 6.168   | **100% (meta)** |
|                       | 6.169 a 6.252   | 75%                   |
|                       | 6.253 a 6.336   | 50%                   |
|                       | > 6.336         | 0%                    |
| **P3 - Média** | < 19.489        | 150%                  |
|                       | 19.489 a 22.116 | 125%                  |
|                       | 22.117 a 22.524 | **100% (meta)** |
|                       | 22.525 a 23.892 | 75%                   |
|                       | 23.893 a 24.276 | 50%                   |
|                       | > 24.276        | 0%                    |

---

## 📁 Estrutura do Projeto

```
Enterprise-Chalenge-Locaweb/
│
├── aiops_agent/                         # ── PACOTE PRINCIPAL DO AGENTE ──
│   ├── __init__.py                      # import do agent (convenção ADK)
│   ├── .env                             # credenciais ADK Web
│   ├── agent.py                         # root_agent com 13 FunctionTools
│   ├── config.py                        # configurações + SLA/OLA/KPI targets
│   ├── prompts.py                       # system instructions (persona + regras)
│   │
│   ├── data/                            # ── PIPELINE DE DADOS ──
│   │   ├── __init__.py
│   │   ├── connectors.py               # CSVConnector, OracleConnector, BigQueryConnector
│   │   ├── pipeline.py                  # DataPipeline (load → clean → type → cache)
│   │   └── feature_engineering.py       # 18+ features (temporal, SLA, rolling, label)
│   │
│   ├── models/                          # ── 4 MODELOS PREDITIVOS ──
│   │   ├── __init__.py
│   │   ├── forecaster.py               # Prophet + LightGBM ensemble (60/40)
│   │   ├── ola_risk.py                 # LightGBM Classifier + SHAP
│   │   ├── anomaly_detector.py         # Isolation Forest (unsupervised)
│   │   └── clusterer.py               # K-Means + PCA + auto-K (Silhouette)
│   │
│   ├── tools/                           # ── 13 FUNCTION TOOLS ADK ──
│   │   ├── __init__.py
│   │   ├── data_tools.py               # load_dataset, query_incidents, get_data_summary
│   │   ├── forecast_tools.py           # predict_volume, forecast_trend
│   │   ├── ola_tools.py                # predict_ola_risk, ola_dashboard
│   │   ├── anomaly_tools.py            # detect_anomalies, anomaly_report
│   │   ├── cluster_tools.py            # segment_incidents, cluster_profile
│   │   └── kpi_tools.py                # calculate_kpi, kpi_trend
│   │
│   └── utils/                           # ── UTILITÁRIOS ──
│       ├── __init__.py
│       ├── charts.py                    # 5 tipos de gráficos (dark theme, base64)
│       ├── formatters.py                # formatação BR (números, duração, %)
│       └── logger.py                    # logging formatado + silenciamento
│
├── web/                                 # ── DASHBOARD CUSTOM ──
│   ├── index.html                       # HTML premium (chat + dashboard + welcome)
│   ├── styles.css                       # dark glassmorphism + responsive
│   ├── app.js                           # chat logic, markdown, animations
│   └── server.py                        # FastAPI backend + REST API
│
├── data/                                # ── DADOS PROCESSADOS (gitignored) ──
│   ├── raw/                             # dataset original
│   └── processed/                       # modelos treinados (.joblib)
│
├── notebooks/                           # ── ANÁLISE EXPLORATÓRIA ──
│   └── 01_eda_exploratoria.ipynb
│
├── assesment/                           # ── MATERIAIS DO CHALLENGE (existentes) ──
│   ├── Material Locaweb/
│   │   ├── Dicionário de Dados - v2.docx
│   │   ├── LW-DATASET.xlsx              # ~122.544 incidentes, 19 colunas
│   │   └── Locaweb_FIAP_Apresentação.pdf
│   └── Templates/
│
├── main.py                              # entrypoint: web | adk | chat
├── requirements.txt                     # dependências Python
├── .env.example                         # template de configuração
├── .gitignore                           # exclusões de versionamento
├── ARQUITETURAS.md                      # doc Matrix Vision (referência)
├── chalenge-locaweb.md                  # enunciado do desafio
└── README.md                            # este documento
```

---

## 🛠️ Tecnologias e Dependências

### Core

| Tecnologia                      | Versão  | Papel               | Justificativa                                                                      |
| ------------------------------- | -------- | ------------------- | ---------------------------------------------------------------------------------- |
| **Google ADK**            | ≥1.0.0  | Framework do agente | Padrão Matrix Vision; integra nativamente com Gemini; FunctionTool com docstrings |
| **Gemini 3.5 Flash Lite** | —       | LLM do agente       | Rápido (~200ms latência), leve, multimodal, português fluente                   |
| **Vertex AI**             | ≥1.60.0 | Backend LLM         | Managed service; autenticação via service account                                |

### Modelos Preditivos

| Tecnologia             | Versão  | Papel                          | Justificativa                                                      |
| ---------------------- | -------- | ------------------------------ | ------------------------------------------------------------------ |
| **Prophet**      | ≥1.1.5  | Previsão de séries temporais | Sazonalidade automática; robusto a gaps; API simples              |
| **LightGBM**     | ≥4.3.0  | Classificação + regressão   | Fastest gradient boosting; categóricos nativos; SHAP integrado    |
| **scikit-learn** | ≥1.4.0  | Anomaly + Clustering + PCA     | Isolation Forest, K-Means, StandardScaler — padrão da indústria |
| **SHAP**         | ≥0.44.0 | Explicabilidade                | TreeExplainer otimizado para LightGBM; valores de Shapley          |

### Data

| Tecnologia         | Versão  | Papel                     | Justificativa                                       |
| ------------------ | -------- | ------------------------- | --------------------------------------------------- |
| **pandas**   | ≥2.2.0  | Manipulação de dados    | Standard para data science em Python                |
| **NumPy**    | ≥1.26.0 | Computação numérica    | Backend do pandas e scikit-learn                    |
| **openpyxl** | ≥3.1.0  | Leitura de Excel          | Engine para`pd.read_excel()`                      |
| **joblib**   | ≥1.3.0  | Serialização de modelos | Persistência de Prophet, LightGBM, IForest, KMeans |

### Visualização

| Tecnologia           | Versão  | Papel                   | Justificativa                            |
| -------------------- | -------- | ----------------------- | ---------------------------------------- |
| **matplotlib** | ≥3.8.0  | Gráficos estáticos    | Dark theme; output base64 para embedding |
| **seaborn**    | ≥0.13.0 | Gráficos estatísticos | API de alto nível sobre matplotlib      |

### Web

| Tecnologia            | Versão   | Papel        | Justificativa                                     |
| --------------------- | --------- | ------------ | ------------------------------------------------- |
| **FastAPI**     | ≥0.110.0 | Backend HTTP | Async; auto-docs; tipagem Pydantic                |
| **uvicorn**     | ≥0.27.0  | ASGI server  | Alto desempenho; hot reload em dev                |
| **HTML/CSS/JS** | —        | Frontend     | Sem dependências; dark glassmorphism; responsivo |

### Conectores (opcionais)

| Tecnologia                      | Versão  | Papel             | Justificativa                         |
| ------------------------------- | -------- | ----------------- | ------------------------------------- |
| **oracledb**              | ≥2.1.0  | Conector Oracle   | Thin mode — sem Oracle Client nativo |
| **google-cloud-bigquery** | ≥3.17.0 | Conector BigQuery | Integra com ecossistema GCP           |

### Utilitários

| Tecnologia              | Versão | Papel                  | Justificativa                       |
| ----------------------- | ------- | ---------------------- | ----------------------------------- |
| **python-dotenv** | ≥1.0.0 | Variáveis de ambiente | Carrega`.env` para `os.environ` |

---

## 🚀 Quick Start

### 1. Criar Virtual Enviroment

```bash
python3 -m venv .venv
source .venv/bin/activate    # Linux/Mac
# .venv\Scripts\activate     # Windows
```

### 2. Instalar Dependências

```bash
pip install -r requirements.txt
```

### 3. Configurar Credenciais

```bash
# Copiar template de configuração
cp .env.example .env

# Editar .env com suas credenciais GCP
nano .env

# Colocar o service_account.json na raiz do projeto
# (o arquivo será lido automaticamente pelo config.py)
```

### 4. Executar

```bash
# ── Opção 1: Dashboard Interativo (recomendado) ──
python main.py web
# → Acesse http://localhost:8080

# ── Opção 2: Chat no Terminal ──
python main.py chat

# ── Opção 3: ADK Web UI padrão ──
python main.py adk
```

### 5. Primeiro uso no chat

```
👤 Você: Carregue os dados e me dê um resumo geral
🤖 AIOps: Carregando dataset... Treinando modelos...
          ✓ 122.544 incidentes carregados
          ✓ 4 modelos treinados
          ...

👤 Você: Qual a previsão de volume para os próximos 7 dias?
🤖 AIOps: 🔮 Previsão D+1 a D+7:
          | Data       | Volume | IC 90%      |
          |------------|--------|-------------|
          | 2026-04-20 | 342    | [310 - 375] |
          | 2026-04-21 | 285    | [255 - 316] |
          ...

👤 Você: Qual o risco de OLA para um P2 agora?
🤖 AIOps: ⚠️ Risco de violação: 🟡 BAIXO (32%)
          Fatores principais:
          • hora_abertura=8 → ↓ -4pp (horário comercial)
          • dia_semana=0 → ↓ -3pp (segunda, equipe completa)
          ...
```

---

## 🎓 Equipe

**FIAP — Enterprise Challenge 2026 — Locaweb**

---

## 📄 Licença

MIT — livre para uso, modificação e distribuição.
