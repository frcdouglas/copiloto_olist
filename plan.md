# Plano de Projeto — Copiloto de Inteligência de Produto e Retenção (Olist E-Commerce)

> **Resumo Executivo:** Sistema ponta a ponta de inteligência de produto e retenção para e-commerce baseado nos dados reais da **Olist Brazilian E-Commerce** (`base_de_dados/`). Combina **SQL analítico** (PostgreSQL), **análise de sentimento e categorização via Deep Learning** em reviews reais (MongoDB + Hugging Face/PyTorch otimizado para CPU), **predição de risco de churn/detração explicável** (XGBoost/LightGBM + SHAP + MLflow) e **IA Generativa com RAG** (LangChain + Qdrant) para cruzar diagnóstico preditivo com políticas internas e gerar ações concretas de retenção e produto — tudo servido via **FastAPI**, visualizado em **Streamlit** e empacotado em **Docker Compose** com testes automatizados (**Pytest**) e **CI (GitHub Actions)**.

---

## 1. Decisões Arquiteturais e Premissas Fechadas

| Dimensão | Decisão Definida | Justificativa Técnica |
| :--- | :--- | :--- |
| **Domínio e Dataset** | **E-commerce real (Olist)** usando os 9 CSVs já disponíveis em `base_de_dados/` | Mantém 100% de fidelidade aos dados reais de pedidos, logística, pagamentos e reviews em português, sem fabricar colunas artificiais de assinatura/plano. |
| **Definição do Target** | **Risco de Churn / Detração Pós-Pedido** (cancelamento, indisponibilidade ou experiência detratora severa que inviabiliza recompra) com split temporal rigoroso | Na Olist, ~97% dos compradores fazem apenas 1 pedido. Modelar risco de perda/detração + abandono é aderente ao negócio real de marketplace e evita *target* artificial. |
| **Banco Relacional** | **PostgreSQL (`olist`) com Arquitetura Medallion (`bronze`, `silver`, `gold`)** | Camada `bronze` (espelho bruto dos 9 CSVs), `silver` (limpa/tipada/normalizada com PKs, FKs e deduplicação) e `gold` materializada em **tabelas físicas** (visão 360º EDA, Feature Store SQL com Window Functions e KPIs pré-calculados). |
| **Banco NoSQL** | **MongoDB 7** | Armazena os reviews desestruturados da Olist, enriquecimentos de NLP (sentimento + motivo) e logs das recomendações geradas pelo Copiloto. |
| **Banco Vetorial & RAG** | **Qdrant + LangChain** | Qdrant roda como serviço dedicado no Docker (com painel web em `:6333/dashboard` e filtros por metadados) integrado ao ecossistema LangChain. |
| **Provedor de LLM (RAG)** | **Configurável via LangChain (`.env`)**: padrão em nuvem gratuita (**Gemini API** ou **Groq**), com opção de fallback para **Ollama** local | Como o ambiente local é **CPU-only**, usar API gratuita garante latência baixa (< 3s) e zero pressão de RAM no Docker, mantendo desacoplamento de fornecedor via `LLMFactory`. |
| **Hardware & NLP (DL)** | **Otimizado para CPU local** | Inferência em lotes (`batching`), modelos leves/multilíngues (ou BERTimbau com checkpointing incremental no MongoDB / ONNX opcional) para processar reviews sem exigir GPU dedicada. |
| **Interface & MLOps** | **Streamlit + MLflow + Pytest + GitHub Actions** | Entrega completa de portfólio sênior: demo interativa consumindo a própria FastAPI, rastreamento de experimentos, testes automatizados e CI. |
| **Padrão Bilíngue** | **Código e API em inglês**; **README, EDA executiva, base RAG e interface em português (PT-BR)** | Alinha engenharia ao padrão internacional de mercado e aproveita naturalmente os textos reais em português da Olist. |
| **Versão do Python** | **Python 3.11 (ou 3.12)** no Docker e no ambiente virtual local | O host atual possui `Python 3.14.7`, versão ainda sem wheels pré-compilados estáveis para todo o stack de PyTorch, SHAP e LightGBM. Fixar `3.11` garante builds rápidos e determinísticos. |

---

## 2. Arquitetura do Sistema

```mermaid
flowchart TD
    CSV["CSVs Olist (base_de_dados/)"] --> ETL["Pipeline de Ingestão (Python)"]

    ETL --> PG[("PostgreSQL 16\nDados Transacionais + Feature Store SQL")]
    ETL --> MG[("MongoDB 7\nReviews Brutos + Enriquecimento NLP")]

    MG --> NLP["Pipeline NLP - CPU\n(PyTorch / Hugging Face)"]
    NLP -->|"Sentimento + Categoria"| MG

    PG --> ML["Treinamento ML Tabular\n(XGBoost / LightGBM + SHAP)"]
    MG -->|"Sinais Históricos (Sem Leakage)"| ML
    ML --> MLF["MLflow\n(Experimentos + Registro de Modelos)"]

    KB["Base de Conhecimento\n(8 Docs Markdown PT-BR)"] --> ING["Chunking + Embeddings\n(Multilingual MiniLM)"]
    ING --> QD[("Qdrant\nBanco Vetorial")]

    subgraph Serving ["Camada de Serving e Aplicação (Docker Compose)"]
        API["FastAPI\n(REST + Pydantic + Swagger)"]
        RAG["Motor RAG\n(LangChain + LLM via .env)"]
        UI["Streamlit\n(Dashboard & Chat Demo)"]
    end

    MLF -->|"Modelo + SHAP Explainer"| API
    PG --> API
    MG --> API
    QD --> RAG
    API <--> RAG
    UI <-->|"HTTP / JSON"| API
```

---

## 3. Stack Tecnológica Detalhada

| Camada | Tecnologia | Uso no Projeto |
| :--- | :--- | :--- |
| **Linguagem & Pacotes** | Python 3.11, `uv` (ou `pip` + `pyproject.toml`), `ruff` | Gestão reprodutível de dependências, lint e formatação padronizada. |
| **Dados & SQL** | PostgreSQL 16, SQLAlchemy 2.0, `psycopg`, Pandas / Polars | Modelagem relacional, CTEs, Window Functions e agregações para KPIs e features. |
| **NoSQL** | MongoDB 7, `pymongo` / `motor` | Persistência de reviews textuais, resultados de NLP e histórico de interações do Copiloto. |
| **Deep Learning (NLP)** | PyTorch (CPU), Hugging Face `transformers`, `sentence-transformers` | Análise de sentimento PT-BR, classificação de motivo de reclamação e embeddings densos locais. |
| **Machine Learning & XAI** | Scikit-learn, XGBoost, LightGBM, SHAP, Optuna (opcional) | Benchmark tabular, calibração de probabilidades e explicabilidade local/global. |
| **Experimentação (MLOps)** | MLflow | Versionamento de runs, hiperparâmetros, métricas (PR-AUC, ROC-AUC, F1) e artefatos de modelo. |
| **IA Generativa (RAG)** | LangChain (`langchain`, `langchain-qdrant`, `langchain-google-genai`, `langchain-groq`), Qdrant | Indexação semântica com metadados, busca híbrida/filtrada e síntese fundamentada em políticas internas. |
| **API & Validação** | FastAPI, Pydantic v2, Uvicorn, `httpx` | Endpoints tipados, validação estrita, documentação automática (`/docs`) e healthchecks. |
| **Interface Demo** | Streamlit, Plotly | Painel executivo de KPIs, diagnóstico individual de churn + SHAP e chat com o Copiloto. |
| **Infra & Qualidade** | Docker, Docker Compose, Pytest, GitHub Actions | Orquestração local com um comando, suíte de testes e integração contínua. |

---

## 4. Mapeamento dos Dados (`base_de_dados/`) e Estratégia Anti-Leakage

### 4.1 Inventário Atual em `base_de_dados/`

| Arquivo CSV | Linhas (aprox.) | Destino | Papel na Arquitetura |
| :--- | ---: | :--- | :--- |
| `olist_customers_dataset.csv` | 99.441 | PostgreSQL (`customers`) | Identidade do comprador (`customer_unique_id`), cidade, UF e CEP. |
| `olist_orders_dataset.csv` | 99.441 | PostgreSQL (`orders`) | Status do pedido e timestamps de compra, aprovação, envio, entrega e previsão. |
| `olist_order_items_dataset.csv` | 112.650 | PostgreSQL (`order_items`) | Itens por pedido, `product_id`, `seller_id`, preço e frete. |
| `olist_order_payments_dataset.csv` | 103.886 | PostgreSQL (`order_payments`) | Meio de pagamento, número de parcelas e valor pago. |
| `olist_products_dataset.csv` | 32.951 | PostgreSQL (`products`) | Categoria, dimensões, peso e fotos (corrigindo na carga os typos `*_lenght` do CSV original). |
| `olist_sellers_dataset.csv` | 3.095 | PostgreSQL (`sellers`) | Localização dos vendedores para cálculo de distância e SLA regional. |
| `olist_geolocation_dataset.csv` | 1.000.163 | PostgreSQL (`geolocation_agg`) | Agregado por `zip_code_prefix` (média de lat/lng) na ingestão para evitar explosão de joins. |
| `product_category_name_translation.csv` | 71 | PostgreSQL (`category_translation`) | Tradução PT/EN das categorias de produto. |
| `olist_order_reviews_dataset.csv` | ~99.224 reviews (~41k com texto) | MongoDB (`order_reviews`) + resumo relacional | Textos reais em português (`review_comment_title`, `review_comment_message`), nota e datas. |

### 4.2 Definição de Target e Prevenção Rigorosa de Data Leakage

> [!IMPORTANT]
> **Por que isso é crítico neste projeto?**
> Misturar o sentimento do *próprio* review de um pedido com um target derivado da nota daquele *mesmo* review gera **data leakage severo** (métricas infladas artificialmente que falham em produção). O plano separa explicitamente **predição de risco** de **diagnóstico pós-feedback**.

1. **Definição do Target (`is_churn_risk`) — Granularidade por Pedido/Cliente**:
   - `1` (Alto Risco de Perda / Detração): `order_status IN ('canceled', 'unavailable')` **OU** `review_score <= 2` (cliente detrator severo com altíssima probabilidade de abandono e reclamação).
   - `0` (Retenção Saudável): pedido entregue com `review_score >= 3` (ou análise de sensibilidade separando neutros `score = 3` na EDA da Sprint 1).
2. **Features Permitidas no Modelo Tabular (Zero Leakage)**:
   - **Operacionais & Logísticas (PostgreSQL)**: atraso na entrega em dias (`delivered - estimated`), tempo de aprovação, tempo até postagem na transportadora, razão `freight_value / price`, distância Haversine estimada entre CEP do cliente e do seller, peso/volume do produto, número de itens, número de sellers distintos no mesmo pedido, método de pagamento e parcelas.
   - **Históricas Temporais via Window Functions (PostgreSQL + MongoDB)**: usando exclusivamente registros **estritamente anteriores** à data da compra (`order_purchase_timestamp < t`):
     - Taxa histórica de atraso e volume de pedidos do `seller_id` nos últimos 90 dias.
     - **Sentimento médio histórico (DL/NLP)** e **taxa de reclamação por categoria** do `seller_id` e da `product_category_name` até o dia anterior ao pedido `t`.
     - Histórico prévio do `customer_unique_id` (quantidade de compras anteriores, recência, gasto acumulado, variação de gasto nos últimos 3 meses para clientes recorrentes e sentimento médio anterior).
3. **Validação Temporal (Out-of-Time Split)**:
   - **Treino**: pedidos até `2018-04-30`
   - **Validação**: `2018-05-01` a `2018-06-15`
   - **Teste (Holdout)**: `2018-06-16` em diante
   - Evita vazamento temporal de sazonalidade e de estatísticas históricas de vendedores.
4. **Integração no Copiloto (Tempo de Execução)**:
   - O endpoint `POST /predict` calcula a probabilidade de churn/detração e os **top fatores SHAP** usando features sem leakage.
   - Quando existe um review recente do cliente no **MongoDB**, o Copiloto enriquece o contexto enviado ao **RAG** com o texto real, o sentimento e a categoria da reclamação classificada pelo modelo Transformer — permitindo recomendações cirúrgicas de retenção.

---

## 5. Estrutura de Diretórios Proposta

```text
copiloto-inteligencia-produto-retencao/
├── .github/
│   ├── workflows/
│   │   └── ci.yml                       # Lint (ruff), Pytest e validação Docker
│   ├── ISSUE_TEMPLATE/
│   │   ├── feature.md
│   │   └── sprint_task.md
│   └── pull_request_template.md
├── base_de_dados/                       # CSVs brutos da Olist (não versionar arquivos grandes no Git)
├── data/
│   ├── processed/                       # Snapshots locais intermediários (gitignored)
│   └── models/                          # Artefatos exportados/fallback caso MLflow offline
├── knowledge_base/                      # 8 documentos internos em Markdown (PT-BR) para o RAG
│   ├── 01_politica_retencao_vouchers.md
│   ├── 02_manual_logistica_atrasos.md
│   ├── 03_politica_trocas_reembolsos.md
│   ├── 04_playbook_qualidade_sellers.md
│   ├── 05_faq_bugs_pagamento_rastreio.md
│   ├── 06_guia_comunicacao_cs.md
│   ├── 07_matriz_priorizacao_produto.md
│   └── 08_politica_clientes_recorrentes_vip.md
├── notebooks/
│   ├── 01_eda_product_intelligence.ipynb
│   └── 02_model_benchmark_shap.ipynb
├── sql/
│   ├── 01_bronze_schema.sql             # Camada Bronze: espelho bruto dos 9 CSVs (TEXT + ingested_at)
│   ├── 02_silver_transform.sql          # Camada Silver: limpeza, tipagem, PKs/FKs e deduplicação
│   └── 03_gold_marts.sql                # Camada Gold: tabelas físicas (EDA, Feature Store e KPIs)
├── src/
│   ├── config/
│   │   └── settings.py                  # Pydantic Settings (.env)
│   ├── data/
│   │   ├── ingest_bronze.py             # Carga idempotente via PostgreSQL COPY para bronze.*
│   │   ├── run_medallion.py             # Orquestrador Bronze -> Silver -> Gold + validações
│   │   ├── check_db.py                  # Diagnóstico de conexão e inventário dos schemas
│   │   └── ingest_mongo.py              # Carga dos reviews desestruturados no MongoDB
│   ├── nlp/
│   │   ├── sentiment_pipeline.py        # Inferência Transformer em lote (CPU-friendly)
│   │   └── complaint_classifier.py      # Categorização de motivos de reclamação
│   ├── ml/
│   │   ├── train.py                     # Benchmark LR/XGBoost/LightGBM + registro MLflow
│   │   ├── evaluate.py                  # Métricas, calibração e gráficos SHAP
│   │   └── explainer.py                 # Wrapper SHAP TreeExplainer para inferência
│   ├── rag/
│   │   ├── ingest_docs.py               # Chunking + embeddings + upsert no Qdrant
│   │   ├── llm_factory.py               # Abstração LangChain (Gemini / Groq / Ollama)
│   │   ├── retriever.py                 # Busca semântica com filtros de metadados
│   │   └── copilot_chain.py             # Chains: /copilot/ask e recomendação de retenção
│   ├── api/
│   │   ├── main.py                      # App FastAPI + lifespan (conexões e modelo)
│   │   ├── schemas/                     # Contratos Pydantic v2 (predict, copilot, analytics)
│   │   ├── routers/                     # health.py, predict.py, copilot.py, analytics.py
│   │   └── services/                    # Orquestração de negócio desacoplada dos routers
│   └── dashboard/
│       └── app.py                       # Interface demo Streamlit consumindo a FastAPI
├── tests/
│   ├── unit/                            # Testes de features, schemas, LLM/RAG mocks
│   └── integration/                     # Testes de endpoints FastAPI com TestClient
├── docker/
│   ├── api.Dockerfile                   # Imagem Python 3.11-slim para a API
│   └── dashboard.Dockerfile             # Imagem leve para o Streamlit
├── docker-compose.yml                   # Postgres, MongoDB, Qdrant, MLflow, API e Streamlit
├── .env.example
├── .gitignore
├── pyproject.toml
├── plan.md                              # Este plano de projeto
└── README.md                            # Documentação executiva em PT-BR com insights da EDA
```

---

## 6. Governança Ágil (GitHub Projects & Fluxo de Trabalho)

- **Quadro Kanban no GitHub Projects**: 5 colunas (`Backlog` → `Ready` → `In Progress` → `In Review` → `Done`).
- **Milestones**: 4 marcos correspondentes às 4 Sprints de 1 semana (`Sprint 1` a `Sprint 4`).
- **Labels padronizadas**: `data-eng`, `sql`, `eda`, `nlp`, `ml`, `rag`, `api`, `dashboard`, `devops`, `tests`, `docs`.
- **Fluxo Git**:
  - `main` protegida; cada Issue gera uma branch (`feat/s1-postgres-ingestion`, `feat/s2-nlp-sentiment`, etc.).
  - Pull Request vinculado à Issue (`Closes #N`), com checklist de revisão e validação automática via GitHub Actions (a partir da Sprint 1/4).

---

## 7. Cronograma de Desenvolvimento — 4 Sprints (4 Semanas)

### Sprint 1 (Semana 1): Dados, SQL Avançado e Análise de Produto (EDA)
**Objetivo:** Construir a fundação de dados confiável (PostgreSQL + MongoDB), gerar a tabela de features sem *leakage* via SQL avançado e produzir diagnósticos acionáveis de produto.

- **Entregas e Tarefas (Issues sugeridas):**
  1. **Setup do Repositório & Infra Base**: `pyproject.toml` (Python 3.11), `.gitignore` (ignorando CSVs pesados e `.env`), `.env.example`, templates de Issue/PR e `docker-compose.yml` inicial subindo **PostgreSQL 16** e **MongoDB 7**.
  2. **Modelagem Relacional e Ingestão PostgreSQL (`sql/01_schema.sql`, `src/data/ingest_postgres.py`)**:
     - Criar schema normalizado com PKs, FKs e índices em `order_purchase_timestamp`, `customer_unique_id`, `seller_id`, `product_id`.
     - Tratar anomalias conhecidas da Olist (typos `product_name_lenght`, deduplicação de CEP na `geolocation` por mediana/média de lat/lng, datas nulas em pedidos cancelados).
     - Script idempotente (reexecutável sem duplicar registros).
  3. **Ingestão NoSQL MongoDB (`src/data/ingest_mongo.py`)**:
     - Carregar todos os registros de `olist_order_reviews_dataset.csv` na coleção `order_reviews` com metadados relacionais (`order_id`, `customer_unique_id`, `seller_id`, `product_category_name`, `order_purchase_timestamp`), criando índices para busca rápida por cliente/pedido.
  4. **Engenharia de Features em SQL Avançado (`sql/02_feature_engineering.sql`)**:
     - Construir `mart_order_churn_features` usando **CTEs**, **Window Functions** (`OVER (PARTITION BY ... ORDER BY ... ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)`), agregações condicionais e cálculo de distância geográfica (Haversine).
     - Incluir: atraso de entrega, SLA de postagem, razão frete/preço, taxa histórica de atraso do seller, volume do seller nos últimos 90 dias, recorrência do cliente e variação de gasto nos últimos 3 meses (para recorrentes).
  5. **Análise Exploratória Orientada a Negócio (`notebooks/01_eda_product_intelligence.ipynb`)**:
     - Responder perguntas reais de produto:
       - Qual o ponto de inflexão entre dias de atraso e queda brusca no `review_score`?
       - Quais categorias de produto, rotas regionais (UF origem → UF destino) e sellers concentram maior taxa de detratores/cancelamentos?
       - Qual o impacto da razão frete/preço na insatisfação e nos cancelamentos?
       - Quais temas dominam os reviews negativos (análise de n-grams / frequência inicial)?
     - Consolidar **3 a 5 recomendações práticas de produto** diretamente no `README.md`.
- **Critério de Aceite da Sprint 1:** Bancos populados com 100% de integridade, query de features rodando sem vazamento temporal e notebook de EDA com recomendações documentadas no `README.md`.

---

### Sprint 2 (Semana 2): Deep Learning (NLP em CPU), ML Tabular (Churn), SHAP e MLflow
**Objetivo:** Extrair inteligência estruturada dos textos reais no MongoDB sem precisar de GPU, treinar e versionar o melhor modelo de risco de churn com explicabilidade local e global.

- **Entregas e Tarefas (Issues sugeridas):**
  1. **Pipeline de Deep Learning — Sentimento em CPU (`src/nlp/sentiment_pipeline.py`)**:
     - Filtrar reviews com texto não vazio (~41k registros) no MongoDB.
     - Aplicar modelo Transformer pré-treinado em PyTorch para português/multilíngue com execução otimizada para CPU (`torch.no_grad()`, `batch_size=32/64`, truncamento em `max_length=128` e gravação em lotes com checkpoint `nlp_processed: true` no MongoDB para permitir retomar sem retrabalho).
     - Candidatos a avaliar rapidamente em amostra de 500 reviews (latência CPU vs acurácia frente ao `review_score`):
       - `pysentimiento/bertweet-pt-sentiment` (especializado em PT-BR) ou
       - `lxyuan/distilbert-base-multilingual-cased-sentiments-student` (DistilBERT muito rápido em CPU) ou
       - `neuralmind/bert-base-portuguese-cased` (BERTimbau, com opção de quantização/ONNX).
     - Persistir `sentiment_label` (`positive`, `neutral`, `negative`) e `sentiment_score` (0 a 1) no MongoDB.
  2. **Categorização de Motivos de Reclamação (`src/nlp/complaint_classifier.py`)**:
     - Classificar os reviews negativos/neutros (~14k–18k textos) nas categorias de negócio: `delivery_delay`, `wrong_or_missing_item`, `damaged_or_defective`, `product_quality`, `freight_or_price`, `seller_or_support`, `other`.
     - **Estratégia CPU-friendly**: gerar embeddings locais com `paraphrase-multilingual-MiniLM-L12-v2` e combinar protótipos semânticos / classificador leve validado em amostra anotada manualmente (150–200 reviews) para garantir alta velocidade na CPU (< 5 min) e métricas auditáveis (F1 macro).
  3. **Integração dos Sinais NLP na Feature Table (Sem Leakage)**:
     - Exportar agregados históricos de sentimento e taxa de reclamação por `seller_id`, `product_category_name` e `customer_unique_id` (sempre estritamente anteriores à data `t` do pedido) para o PostgreSQL (`seller_nlp_history` / atualização do `mart_order_churn_features`).
  4. **Treinamento ML Tabular + MLflow (`src/ml/train.py`, `notebooks/02_model_benchmark_shap.ipynb`)**:
     - Subir tracking do **MLflow** (experimento `olist-churn-prediction`).
     - Comparar 3 famílias de modelos sob **split temporal**:
       - Baseline: `LogisticRegression` (com `StandardScaler` + `OneHotEncoder`)
       - `XGBoost` (`XGBClassifier`)
       - `LightGBM` (`LGBMClassifier`)
     - Tratar desbalanceamento (`scale_pos_weight` / `class_weight`) e avaliar: **PR-AUC** (métrica principal), **ROC-AUC**, **F1** (com ajuste de threshold orientado a custo de retenção), **Recall@Top20%** e **Brier Score**.
     - Registrar melhor modelo, pré-processador, métricas e assinatura no **MLflow Model Registry**.
  5. **Explicabilidade com SHAP (`src/ml/explainer.py`)**:
     - Implementar `TreeExplainer` gerando:
       - Gráficos globais (`summary_plot` / beeswarm) salvos como artefatos no MLflow e no README.
       - Função de inferência local retornando os **Top 5 fatores de risco em linguagem de negócio** (ex.: `delivery_delay_days: +0.34`, `seller_historical_negative_rate: +0.18`).
- **Critério de Aceite da Sprint 2:** Reviews enriquecidos no MongoDB, experimento comparativo registrado no MLflow, modelo campeão salvo e `explainer.py` gerando contribuições SHAP coerentes em < 200ms por cliente.

---

### Sprint 3 (Semana 3): Base de Conhecimento e IA Generativa com RAG (LangChain + Qdrant)
**Objetivo:** Construir a base documental corporativa, indexá-la no Qdrant e criar o Copiloto LangChain capaz de responder perguntas estratégicas e prescrever ações personalizadas de retenção.

- **Entregas e Tarefas (Issues sugeridas):**
  1. **Criação da Base de Conhecimento Corporativa (`knowledge_base/`)**:
     - Redigir **8 documentos ricos e realistas em Markdown (PT-BR)** alinhados aos problemas reais descobertos na EDA da Sprint 1 (atrasos logísticos, fretes altos, avarias/trocas, sellers reincidentes, regras claras de elegibilidade de cupons/vouchers por faixa de risco e ticket médio, FAQ de pagamento/rastreio e matriz de priorização de produto).
     - Incluir frontmatter/metadados estruturados (`doc_type`, `department`, `applies_to_complaint`, `max_discount_pct`, `updated_at`) para suportar filtros no Qdrant.
  2. **Pipeline de Ingestão Vetorial no Qdrant (`src/rag/ingest_docs.py`)**:
     - Adicionar **Qdrant** ao `docker-compose.yml`.
     - Chunking inteligente por cabeçalhos Markdown (`MarkdownHeaderTextSplitter` + `RecursiveCharacterTextSplitter` com overlap controlado, preservando seções e regras de elegibilidade íntegras).
     - Embeddings locais CPU-friendly com `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 dims, excelente suporte a português).
     - Indexação idempotente na coleção `company_knowledge_base` no Qdrant com payload de metadados.
  3. **Motor RAG com LangChain (`src/rag/llm_factory.py`, `src/rag/retriever.py`, `src/rag/copilot_chain.py`)**:
     - Implementar `LLMFactory` configurável via `.env`:
       - `LLM_PROVIDER=gemini` (`langchain-google-genai`, ex.: Gemini Flash) ou `groq` (`langchain-groq`, ex.: Llama 3.3 70B) como opções gratuitas e rápidas.
       - `LLM_PROVIDER=ollama` como alternativa 100% local opcional.
     - Construir 2 fluxos LangChain (LCEL) com prompts estruturados anti-alucinação (obrigando citação de fontes e recusa quando fora da base):
       - **Fluxo 1 — Q&A de Produto (`/copilot/ask`)**: combina busca vetorial no Qdrant + resumo opcional de KPIs/reclamações reais do PostgreSQL/MongoDB para responder perguntas abertas do time de produto.
       - **Fluxo 2 — Prescrição de Retenção (`/predict` integrado)**: recebe probabilidade de churn + Top fatores SHAP + último review/categoria do MongoDB → consulta documentos pertinentes no Qdrant (filtrados por categoria de problema quando aplicável) → gera diagnóstico + ação de contorno + benefício elegível + justificativa citando a política interna.
  4. **Avaliação Qualitativa e Automatizada do RAG**:
     - Criar conjunto de **10–15 perguntas de teste** (golden set) verificando: relevância dos chunks recuperados (*Hit Rate@k*), aderência às políticas (sem inventar descontos fora da regra) e presença de citações corretas.
- **Critério de Aceite da Sprint 3:** Coleção Qdrant populada e inspecionável via dashboard, ambos os fluxos LangChain retornando respostas fundamentadas com fontes citadas e validados no golden set.

---

### Sprint 4 (Semana 4): FastAPI, Streamlit, Docker Compose, Pytest e CI/CD
**Objetivo:** Expor toda a inteligência via API REST robusta, entregar interface visual demo, containerizar a solução completa e garantir qualidade contínua via testes e CI.

- **Entregas e Tarefas (Issues sugeridas):**
  1. **Desenvolvimento da API REST (`src/api/`)**:
     - Camadas limpas (`routers`, `services`, `schemas`, `dependencies`), tratamento padronizado de exceções HTTP (`404`, `422`, `503`), logging estruturado e Swagger customizado (`/docs`).
     - Implementar todos os endpoints (detalhados na Seção 8).
     - Cache leve de carregamento do modelo ML, `TreeExplainer` e embeddings no `lifespan` da aplicação para evitar recargas a cada request.
  2. **Interface Demo em Streamlit (`src/dashboard/app.py`)**:
     - Consome **exclusivamente** os endpoints da FastAPI (arquitetura desacoplada).
     - 3 abas interativas:
       - **Painel Executivo (KPIs)**: taxas de risco/cancelamento, atraso médio, distribuição de sentimentos e top categorias/UFs problemáticas (via `GET /analytics/kpis`).
       - **Diagnóstico de Cliente & Retenção**: seleção de `customer_unique_id` / `order_id`, medidor de risco de churn, gráfico waterfall/barras dos fatores SHAP, último review analisado e plano de retenção gerado pelo RAG (via `POST /predict`).
       - **Copiloto de Produto (Chat RAG)**: chat interativo com histórico, filtro opcional de categoria e exibição expansível das fontes documentais citadas (via `POST /copilot/ask`).
  3. **Orquestração Docker Compose (`docker-compose.yml`, `docker/*.Dockerfile`)**:
     - Subir todos os serviços com `docker compose up --build`:
       - `postgres` (porta `5432`, volume persistente + init SQL)
       - `mongodb` (porta `27017`, volume persistente)
       - `qdrant` (portas `6333`/`6334`, volume persistente)
       - `mlflow` (porta `5000`, opcional via `profiles: ["mlops"]` ou ativo por padrão para consulta de experimentos)
       - `api` (porta `8000`, `depends_on` com `condition: service_healthy`)
       - `dashboard` (porta `8501`, conectado à `api` via rede interna Docker)
     - Script/Makefile de inicialização (ex.: `scripts/bootstrap.py` ou `Makefile`) para executar carga inicial + indexação Qdrant de forma guiada.
  4. **Testes Automatizados e CI (`tests/`, `.github/workflows/ci.yml`)**:
     - **Unitários (`tests/unit/`)**: validação de schemas Pydantic, cálculos de feature engineering/anti-leakage, formatação de fatores SHAP e chains LangChain com LLM/Qdrant mockados.
     - **Integração (`tests/integration/`)**: testes de contrato de todos os endpoints da FastAPI via `TestClient` com dependências injetadas/mockadas.
     - **GitHub Actions CI**: disparo em `push`/`pull_request` executando `ruff check`, `pytest --cov=src` e validação de sintaxe do `docker-compose.yml` / build das imagens.
  5. **Polimento de Portfólio (`README.md`)**:
     - Documentação executiva em PT-BR com: arquitetura visual, resultados do EDA + recomendações de negócio, tabela de benchmark dos modelos + gráfico SHAP, prints/GIFs do Swagger e do Streamlit, e passo a passo de execução em 3 comandos.
- **Critério de Aceite da Sprint 4:** `docker compose up --build` sobe todo o ecossistema saudável, Swagger e Streamlit funcionais de ponta a ponta, pipeline CI verde no GitHub e README pronto para apresentação.

---

## 8. Contratos Preliminares da API (FastAPI)

| Método e Rota | Descrição | Entrada (Exemplo) | Saída Principal |
| :--- | :--- | :--- | :--- |
| `GET /health` | Healthcheck de infraestrutura e modelo carregado | — | Status de `postgres`, `mongodb`, `qdrant`, `ml_model` e versão da API |
| `POST /predict` | Prediz risco de churn/detração, calcula SHAP e gera ação de retenção via RAG | `{"customer_unique_id": "...", "include_retention_plan": true}` (ou `order_id`) | `churn_probability`, `risk_tier` (`low`/`medium`/`high`), `shap_top_factors[]`, `latest_review_nlp`, `retention_recommendation` + `sources[]` |
| `POST /copilot/ask` | Perguntas abertas do time de produto/CS sobre problemas reais + políticas internas | `{"question": "Quais os principais motivos de reclamação em entregas atrasadas e qual política de voucher aplicar?", "category_filter": null, "top_k": 4}` | `answer`, `cited_sources[]` (documento, seção, trecho, score), `related_data_snapshot` |
| `GET /analytics/kpis` | Métricas agregadas de produto, logística, risco e sentimento direto dos bancos | Query params opcionais: `state`, `category`, `start_date`, `end_date` | Total de pedidos, taxa de atraso, taxa de detratores/cancelamento, ticket médio, distribuição de sentimento e top 5 categorias/motivos de reclamação |

---

## 9. Riscos Técnicos e Mitigações

| Risco | Impacto | Mitigação Planejada |
| :--- | :--- | :--- |
| **Incompatibilidade de pacotes ML com Python 3.14 local** | Falha ao instalar PyTorch, SHAP ou LightGBM no Windows | Fixar **Python 3.11** nos Dockerfiles e orientar criação de `.venv` com Python 3.11 (via `uv` ou instalador Python 3.11). |
| **Lentidão do modelo Transformer em CPU local** | Inferência nos ~41k reviews com texto pode levar horas se mal configurada | Usar modelos leves/destilados ou batching otimizado (`max_length=128`), salvar progresso em lotes no MongoDB (idempotente) e disponibilizar flag `--sample-size` para testes rápidos antes da rodada completa. |
| **Data Leakage entre review atual e target de churn** | Métricas irreais no treino e descrédito técnico do projeto | Separar estritamente sinais históricos (`timestamp < t`) usados no treino do diagnóstico pós-review usado no acionamento do RAG, validando tudo em split temporal. |
| **Consumo excessivo de RAM no Docker Desktop (Windows)** | Travamento ao rodar Postgres + Mongo + Qdrant + MLflow + API + Streamlit simultâneos | Configurar limites de memória (`deploy.resources.limits`) no `docker-compose.yml`, rodar LLM via API gratuita (evitando carregar pesos de LLM local na RAM) e deixar `mlflow` sob perfil opcional quando só a demo estiver rodando. |
| **Rate limit ou chave ausente de API de LLM** | Erro no endpoint `/copilot/ask` durante testes/CI | Implementar retry com backoff, abstração `LLMFactory` com alternância fácil entre Gemini/Groq/Ollama e mocks determinísticos para a suíte `pytest` no CI. |
| **Alucinação de descontos ou políticas no RAG** | Copiloto sugerir benefício fora da regra da empresa | Prompt defensivo com regras explícitas de groundedness, temperatura baixa (`0.1`–`0.2`), retorno obrigatório de citações e validação no golden set da Sprint 3. |

---

## 10. Definition of Done (DoD) Geral do Projeto

- [ ] Repositório estruturado com GitHub Projects (Kanban), Milestones das 4 Sprints, Issues e PRs documentados.
- [ ] Todos os 9 CSVs da Olist ingeridos com integridade no PostgreSQL e MongoDB via scripts idempotentes.
- [ ] Feature engineering em SQL avançado (CTEs + Window Functions) sem *data leakage* e notebook de EDA com 3–5 recomendações de produto no `README.md`.
- [ ] Pipeline NLP rodando em CPU com sentimento e categoria de reclamação persistidos no MongoDB.
- [ ] Benchmark de modelos (Baseline vs XGBoost vs LightGBM) com split temporal, SHAP local/global e artefatos rastreados no MLflow.
- [ ] Base de conhecimento (8 docs PT-BR) vetorizada no Qdrant e integrada via LangChain nos fluxos de Q&A e recomendação de retenção.
- [ ] API FastAPI (Swagger completo) + Dashboard Streamlit + Bancos orquestrados com um único comando `docker compose up --build`.
- [ ] Suíte `pytest` cobrindo regras críticas e contratos da API passando automaticamente no GitHub Actions CI.
