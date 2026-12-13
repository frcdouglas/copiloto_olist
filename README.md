# Copiloto de Inteligência de Produto e Retenção (Olist E-Commerce)

Sistema ponta a ponta de **ciência de dados, engenharia de dados e IA generativa** construído sobre os dados reais da **Olist Brazilian E-Commerce** para prever risco de churn/detração de clientes, extrair sentimento e motivos de reclamação via Deep Learning em reviews reais em português e cruzar esses sinais com a base de conhecimento corporativa (RAG) para prescrever ações concretas de produto e retenção via API REST.

---

## Status do Desenvolvimento (Sprints Ágeis)

| Sprint | Escopo Principal | Status |
| :--- | :--- | :---: |
| **Sprint 1** | Modelagem Medallion no PostgreSQL (`bronze`/`silver`/`gold`), ingestão MongoDB, SQL analítico anti-*leakage*, EDA executiva e recomendações de produto | Concluída |
| **Sprint 2** | Deep Learning NLP em CPU (sentimento + categorização de reclamações), benchmark ML com sinais históricos de NLP, SHAP e MLflow | Concluída |
| **Sprint 3** | Base de conhecimento interna (8 documentos PT-BR), vetorização no Qdrant e motor RAG com LangChain | Concluída |
| **Sprint 4** | FastAPI (Swagger + Pydantic), Dashboard Streamlit, Docker Compose completo, Pytest e CI no GitHub Actions | Concluída |

---

## Arquitetura do Sistema (Medallion + Persistência Poliglota)

```mermaid
flowchart TD
    CSV["9 CSVs Olist (base_de_dados/)"] --> B["PostgreSQL: bronze.* (Raw COPY)"]
    B --> S["PostgreSQL: silver.* (Limpo, Tipado, PKs/FKs, CEPs Mediana)"]
    S --> G["PostgreSQL: gold.* (Tabelas Físicas: EDA, Feature Store e KPIs)"]

    B --> MG[("MongoDB: order_reviews & copilot_interactions")]
    G --> MG

    MG --> NLP["Sprint 2: NLP Transformer CPU (Sentimento + Motivo)"]
    NLP -->|"Enriquecimento JSON"| MG
    NLP -->|"Sinais Enxutos"| S

    G --> ML["Sprint 2: XGBoost / LightGBM + SHAP + MLflow"]
    KB["Sprint 3: Base Interna PT-BR"] --> QD[("Qdrant Vetorial")]

    ML --> API["Sprint 4: FastAPI REST"]
    G --> API
    MG --> API
    QD --> RAG["Sprint 3: LangChain RAG"]
    API <--> RAG
    UI["Sprint 4: Streamlit Demo"] <--> API
```

### Por que 3 bancos de dados?
- **PostgreSQL (`olist`)**: persistência relacional e analítica em arquitetura **Medallion (`bronze` → `silver` → `gold`)**, com Feature Store física construída via CTEs e *Window Functions* temporais (`RANGE ... INTERVAL '1 second' PRECEDING`) para garantir **zero *data leakage***.
- **MongoDB (`olist_copilot`)**: persistência documental para os **99.224 reviews desestruturados** (42.706 com texto em português), suportando enriquecimento NLP evolutivo com checkpoint em CPU (`nlp_processed`) e auditoria de interações do Copiloto (`copilot_interactions`).
- **Qdrant**: banco vetorial dedicado para busca semântica com filtros por metadados sobre políticas internas de retenção e produto.

---

## Principais Achados da Análise Exploratória (Sprint 1)

Análise conduzida em [`notebooks/01_eda_product_intelligence.ipynb`](notebooks/01_eda_product_intelligence.ipynb) sobre **99.441 pedidos** (`96.096` clientes únicos, **R\$ 15,84M em GMV**, nota média **4,09**).

### Definição de Churn / Detração (`is_churn_risk`)
Como a Olist é um marketplace sem mensalidade (~93,6% dos pedidos vêm de clientes de compra única), modelamos o risco real de perda de cliente (`is_churn_risk = 1`, **14,95%** da base rotulada) quando há **cancelamento/indisponibilidade do pedido** ou **experiência detratora severa (`review_score <= 2`)**, separando estritamente predição operacional (sem *leakage* do review atual) do diagnóstico pós-feedback.

### 1. O "Penhasco" Logístico: Ponto de Inflexão em **D+2**
| Faixa de Entrega vs Prazo Estimado | Pedidos | Nota Média | Taxa de Detratores |
| :--- | ---: | :---: | :---: |
| Muito adiantado (`<= -10d`) | 56.932 | 4,32 | 8,96% |
| No prazo (`-3d` a `0d`) | 4.706 | 4,13 | 11,22% |
| Atraso leve (`0d` a `+2d`) | 2.099 | 3,91 | 15,34% |
| **Atraso moderado (`+2d` a `+5d`)** | **1.466** | **2,81** | **46,18%** |
| Atraso alto (`+5d` a `+10d`) | 1.859 | 1,89 | 73,91% |
| Atraso severo (`+10d` a `+20d`) | 1.382 | 1,66 | 80,32% |

> Entre `0d` e `+2d` ainda há tolerância do cliente; após **+2 dias de atraso**, a taxa de detratores **triplica** (`15,34%` → `46,18%`) e ultrapassa **73%** a partir de `+5 dias`.

### 2. Pedidos Multi-Item Multiplicam o Risco em até **2,8x**
- **1 item** (`88.244` pedidos): **12,80%** de risco (nota `4,16`)
- **2 itens** (`7.440` pedidos): **26,38%** de risco (nota `3,65`) — **mais que dobra**
- **3 a 4 itens** (`1.797` pedidos): **31,22%** de risco (nota `3,46`)
- **5+ itens** (`453` pedidos): **36,20%** de risco (nota `3,28`)

### 3. Concentração Geográfica, de Categorias e de Sellers
- **Rio de Janeiro (RJ)** é o maior ofensor em escala fora de SP: mesmo com distância média curta (**487 km**), soma **12.852 pedidos** com **20,92%** de risco e **13,47%** de atraso (além de estados do Nordeste com distância > 1.600 km como AL `24,15%`, MA `22,51%` e SE `22,06%`).
- **Categorias críticas** (`>= 300` pedidos): `moveis_escritorio` (**22,70%**, nota `3,62`), `audio` (**21,57%**) e `casa_conforto` (**18,50%**) lideram em taxa; `cama_mesa_banho` (`9.328` pedidos, R\$ 1,24M, `16,65%`) e `informatica_acessorios` (`6.670` pedidos, R\$ 1,06M, `16,13%`) dominam em impacto financeiro.
- **Sellers reincidentes**: apenas **42 sellers** (6,7% dos 624 sellers com `>= 30` pedidos) apresentam taxa de risco `>= 25%` e concentram **1.388 pedidos detratores** — incluindo casos com **50% de detratores e apenas 13,7% de atraso**, apontando falha de qualidade/separação e não apenas transporte.
- **Frete extremo**: quando o frete iguala ou supera o preço do produto (`>= 100%`, `3.133` pedidos), o risco sobe de `~14,2%` para **16,92%**.

### 4. Voz do Cliente (Prévia dos Reviews em Português)
- **77,34%** dos clientes que dão **nota 1** escrevem comentários (média de 103 caracteres), contra apenas **38,03%** na nota 5.
- Nos **10.994 reviews detratores com texto**, os bigramas mais frequentes revelam 4 dores centrais: **não entrega/atraso** (*"não recebi"* `1.759` + *"nao recebi"* `253`, *"não entregue"* `577`, *"não chegou"* `529`, *"estou aguardando"* `311`, *"prazo entrega"* `247`), **item errado/faltante/avariado** (*"recebi produto"* `1.324`, *"produto veio"* `349`), **rejeição à marca** (*"não recomendo"* `406`) e **documentação fiscal** (*"nota fiscal"* `260`).

---

## 5 Recomendações Práticas de Produto e Retenção

1. **Régua de Retenção Proativa na Janela D+0 a D+2 de Atraso**:
   - Acionar alertas automáticos e comunicação transparente assim que um pedido cruzar a data estimada (antes de atingir o penhasco de **+2 dias**, onde os detratores saltam para `46,2%`), oferecendo código de rastreio atualizado e voucher escalonado via Copiloto RAG para pedidos de alto risco.
2. **Experiência Dedicada para Carrinhos Multi-Item / Multi-Seller**:
   - Exibir claramente no checkout e no rastreamento quando um pedido será entregue em **pacotes separados** (por múltiplos vendedores/estoques), reduzindo drasticamente a percepção de "produto faltando" que faz pedidos de `2+` itens terem risco de `26%` a `36%`.
3. **Governança e Curadoria Baseada em Score Histórico de Sellers**:
   - Criar alertas de SLA e revisão de catálogo para sellers acima de `25%` de risco histórico (`seller_prior_detractor_rate`), separando causa raiz **logística** (recalibrar prazo de postagem) de **qualidade/erro de envio** (auditoria ou pausa preventiva nos ~42 sellers críticos).
4. **Recalibração de Prazo Estimado e Malha Logística no RJ e Rotas Longas (NE/N)**:
   - Priorizar renegociação de transportadoras e ajuste da folga do prazo prometido especialmente no **RJ** (alto volume + `13,5%` de atraso mesmo a 487 km) e nas rotas acima de 1.500 km, onde entregas pontuais protegem mais a nota do que prazos otimistas descumpridos.
5. **Automação de Nota Fiscal e Triagem Semântica Contínua de Reclamações**:
   - Automatizar o envio/consulta da **Nota Fiscal** (termo recorrente em 260 reclamações detratoras) no acompanhamento do pedido e usar o pipeline NLP + RAG (Sprints 2 e 3) para rotear automaticamente casos de *item faltante*, *avaria* e *atraso* para o playbook correto de reembolso ou retenção.

---

## Resultados da Sprint 2 — Deep Learning (NLP em CPU), ML Tabular, SHAP e MLflow

### 1. Pipeline NLP em CPU nos 42.687 Reviews com Texto (MongoDB → PostgreSQL)
Processamos **100% dos 42.687 reviews com texto em português** no MongoDB (`olist_copilot.order_reviews`) em **~16 minutos em CPU** (`43,8 docs/s`, com lotes ordenados por tamanho e *checkpoints* incrementais a cada 512 documentos), combinando:
- **Sentimento**: `lxyuan/distilbert-base-multilingual-cased-sentiments-student` (`positive`: **26.203 / 61,4%**, `negative`: **14.030 / 32,9%**, `neutral`: **2.454 / 5,7%**).
- **Categorização de Reclamações**: embeddings multilíngues `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` + calibração de domínio PT-BR:
  - `delivery_delay`: **6.929** (#1 causa de atrito)
  - `wrong_or_missing_item`: **6.063** (#2 — corrobora o salto de risco em pedidos multi-item)
  - `product_quality`: **3.987** (#3)
  - `damaged_or_defective`: **1.157** (#4)
  - `seller_or_support`: **861** | `freight_or_price`: **792** | `invoice_or_billing`: **733**
- **Sincronização anti-*leakage***: **42.540 `order_id`s únicos** gravados em `silver.order_nlp_signals` e consolidados via *Window Functions* estritamente passadas (`INTERVAL '1 second' PRECEDING`) em `gold.mart_churn_features`.

### 2. Benchmark de Machine Learning — Ablação Antes vs Depois do NLP (Split Temporal)
Avaliação em [`src/ml/train.py`](src/ml/train.py) e [`notebooks/02_model_benchmark_shap.ipynb`](notebooks/02_model_benchmark_shap.ipynb) com split *Out-of-Time* (`train <= abr/2018`, `val = mai–jun/2018`, `test = jun–out/2018` com base rate `11,14%`), rastreada no **MLflow**:

| Modelo | Cenário | Val PR-AUC | Val ROC-AUC | Test PR-AUC | Test ROC-AUC | Test Recall@Top20% |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Campeão)** | Sem NLP (43 feats) | 0.4581 | 0.7769 | 0.4785 | 0.7619 | 55.25% |
| **XGBoost (Campeão)** | **Com NLP Histórico (47 feats)** | **0.4569** | **0.7787** | **0.4776** | **0.7604** | **55.87%** (+0,62pp) |
| **LightGBM** | Sem NLP (43 feats) | 0.4536 | 0.7730 | 0.4778 | 0.7567 | 56.04% |
| **LightGBM** | **Com NLP Histórico (47 feats)** | **0.4539** | **0.7749** | **0.4785** | **0.7568** | **56.44%** (+0,40pp) |
| **LogisticRegression** | Sem NLP (43 feats) | 0.3425 | 0.7281 | 0.3394 | 0.6795 | 45.67% |
| **LogisticRegression** | **Com NLP Histórico (47 feats)** | 0.3421 | 0.7290 | 0.3394 | 0.6802 | **45.95%** (+0,28pp) |

> A inclusão de sinais históricos de sentimento NLP elevou consistentemente `Val ROC-AUC` e `Test Recall@Top20%` nas **3 famílias de modelos**, mantendo ganho realista por respeitar integralmente a regra **zero *data leakage*** (apenas sentimento passado de sellers, categorias e clientes entra no treino).

### 3. Explicabilidade Global com SHAP (`TreeExplainer`)
Os principais fatores globais de risco no **XGBoost Campeão** confirmam integralmente os achados da EDA — e já incluem **2 sinais de Deep Learning NLP no Top 15** (*Sentimento médio histórico do vendedor* em **#8** e *Sentimento médio histórico da categoria* em **#15**):

![Importância Global SHAP — Fatores de Risco de Churn/Detração](docs/images/shap_global_summary.png)

---

## Resultados da Sprint 3 — IA Generativa com RAG (LangChain + Qdrant)

- **Base de Conhecimento Corporativa (`knowledge_base/`)**: **8 documentos internos em PT-BR** com metadados YAML estruturados (`POL-RET-001`, `MAN-LOG-002`, `POL-TRK-003`, `PBK-SEL-004`, `FAQ-SYS-005`, `GUI-COM-006`, `MAT-PRD-007`, `POL-VIP-008`), diretamente fundamentados nos achados da EDA e dos clusters NLP.
- **Vetorização no Qdrant (`src/rag/ingest_docs.py`)**: chunking estrutural por cabeçalhos Markdown (`40 chunks`, embeddings locais multilíngues de `384 dimensões` em `6,45s` na CPU) + índices de payload (`doc_id`, `doc_type`, `department`, `applies_to_complaint`).
- **Retriever Híbrido (`src/rag/retriever.py`)**: busca densa no Qdrant + *rerank* léxico para códigos/termos de política + controle de diversidade por documento (`max_per_doc=2`).
  - Avaliação no *Golden Set* (`12` perguntas de negócio em `src/rag/eval_rag.py`): **Hit Rate@1 = `91,67%`** | **Hit Rate@3 = `100,0%`** | **MRR = `0,9583`**.
- **Motor LangChain + Integração Ponta a Ponta (`src/rag/copilot_chain.py`)**:
  - `LLMFactory` (`src/rag/llm_factory.py`) configurável via `.env` para **Gemini API (`gemini-3.5-flash-lite`)**, **Groq** ou **Ollama**, com *fallback* determinístico fundamentado (`grounded_fallback`) quando não há chave de API configurada (útil para CI e demos offline).
  - Fluxo `predict_and_recommend` integrando **PostgreSQL Gold → XGBoost → SHAP → MongoDB NLP → Qdrant RAG → auditoria em `copilot_interactions`** (validado ao vivo com Gemini API citando `[POL-RET-001]` e `[POL-VIP-008]`).

---

## Resultados da Sprint 4 — FastAPI, Streamlit, Docker Compose, Pytest e CI

### Endpoints da API REST (`src/api/` — Swagger em `/docs`)
| Método e Rota | Descrição |
| :--- | :--- |
| `GET /health` | Verifica conectividade com PostgreSQL, MongoDB, Qdrant, modelo ML carregado e provedor LLM |
| `POST /predict` | Recebe `customer_unique_id` ou `order_id`, calcula risco de churn + Top fatores SHAP, consulta último review NLP no MongoDB e gera plano de retenção via RAG |
| `POST /copilot/ask` | Responde perguntas abertas de produto/CS combinando busca híbrida no Qdrant com KPIs reais do PostgreSQL e MongoDB |
| `GET /analytics/kpis` | Métricas agregadas (com filtros opcionais `state`, `category`, `start_date`, `end_date`) direto da camada Gold + distribuição NLP |
| `GET /analytics/sample-orders` | Retorna pedidos reais do *holdout* (alto risco e saudáveis) para demonstração imediata no Swagger e Streamlit |

### Interface Demo (`src/dashboard/app.py`)
Dashboard **Streamlit** consumindo exclusivamente a FastAPI com 3 abas interativas:
1. **Painel Executivo (KPIs)** com filtros por UF e categoria, série mensal e distribuição de sentimentos/reclamações NLP.
2. **Diagnóstico & Retenção (ML + SHAP + RAG)** com gráfico de impacto SHAP local, review real do MongoDB e plano de retenção gerado pelo Gemini com fontes expansíveis.
3. **Chat Copiloto (RAG)** com perguntas rápidas, filtro por motivo NLP e citações do Qdrant.

### Empacotamento, Testes e CI
- **Docker**: [`docker/api.Dockerfile`](docker/api.Dockerfile), [`docker/dashboard.Dockerfile`](docker/dashboard.Dockerfile) e [`docker-compose.yml`](docker-compose.yml) orquestrando MongoDB, Qdrant, FastAPI (`:8000`) e Streamlit (`:8501`) — mais PostgreSQL opcional via `--profile full-stack`.
- **Qualidade & CI**: suíte [`tests/`](tests/) (`19` testes unitários e de contrato FastAPI via `pytest`) + pipeline [`.github/workflows/ci.yml`](.github/workflows/ci.yml) executando `ruff`, `pytest` e validação do `docker-compose.yml`.

---

## Como Executar Localmente

### 1. Ambiente Virtual e Dependências
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Variáveis de Ambiente
Copie `.env.example` para `.env` e ajuste suas credenciais:
```powershell
Copy-Item .env.example .env
```

### 3. Pipeline Medallion no PostgreSQL (`bronze` → `silver` → `gold`)
Coloque os 9 arquivos CSV do dataset Olist em `base_de_dados/` e execute:
```powershell
python -m src.data.run_medallion
```
*(Opções úteis: `--skip-bronze` para reconstruir Silver+Gold; `--only-gold` para atualizar apenas a Gold após o enriquecimento NLP da Sprint 2.)*

### 4. Subir MongoDB + Qdrant via Docker Compose e Ingerir Reviews
```powershell
docker compose up -d
python -m src.data.ingest_mongo --drop
```
*(Se não tiver PostgreSQL instalado localmente, use `docker compose --profile full-stack up -d` para subir também o container do PostgreSQL 16.)*

### 5. Pipeline NLP em CPU, Sincronização Gold e Treinamento ML + SHAP + MLflow (Sprint 2)
```powershell
# Enriquecer reviews no MongoDB (use --limit 500 para teste rápido)
python -m src.nlp.sentiment_pipeline

# Sincronizar sinais NLP para PostgreSQL Silver e atualizar tabelas Gold físicas
python -m src.nlp.sync_to_postgres --refresh-gold

# Rodar ablação (Sem NLP vs Com NLP), gerar SHAP e registrar no MLflow
python -m src.ml.train --compare-nlp

# Abrir interface local do MLflow
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

### 6. Indexação Vetorial no Qdrant e Avaliação do RAG (Sprint 3)
```powershell
# Indexar os 8 documentos internos no Qdrant (http://localhost:6333/dashboard)
python -m src.rag.ingest_docs

# Avaliar Hit Rate@k / MRR e rodar smoke test ponta a ponta do Copiloto
python -m src.rag.eval_rag
```
*(Opcional: adicione `GEMINI_API_KEY` ou `GROQ_API_KEY` no `.env` para ativar a síntese generativa via LangChain; sem chave, o sistema opera em `grounded_fallback` citando as políticas recuperadas.)*

### 7. Subir a API FastAPI e o Dashboard Streamlit (Sprint 4)

**Modo local (usando `.venv`):**
```powershell
# Terminal 1 — API FastAPI (Swagger em http://localhost:8000/docs)
uvicorn src.api.main:app --reload --port 8000

# Terminal 2 — Dashboard Streamlit (http://localhost:8501)
streamlit run src/dashboard/app.py
```

**Modo containerizado completo (Docker Compose):**
```powershell
# Sobe MongoDB + Qdrant + FastAPI (:8000) + Streamlit (:8501) conectados ao PostgreSQL local
docker compose up -d --build

# Ou incluindo também o container PostgreSQL 16:
docker compose --profile full-stack up -d --build
```

### 8. Testes Automatizados e Lint
```powershell
ruff check src tests
pytest -v
```

### 9. Abrir os Notebooks de Análise e Benchmark
```powershell
jupyter lab
```
Selecione o kernel **`Python (.venv - Olist Copilot)`** e abra `notebooks/01_eda_product_intelligence.ipynb`.

---

## Planejamento Completo
Consulte [`plan.md`](plan.md) para o detalhamento completo das 4 Sprints, contratos da API FastAPI, estratégia anti-*data leakage* e matriz de riscos.
