---
doc_id: MAT-PRD-007
title: Matriz de Priorização de Produto a partir de Sinais de Churn e NLP
doc_type: strategy
department: product
applies_to_complaint: delivery_delay,wrong_or_missing_item,damaged_or_defective,product_quality,invoice_or_billing,freight_or_price,seller_or_support
max_discount_pct: 0
updated_at: 2026-12-01
---

# Matriz de Priorização de Produto a partir de Sinais de Churn e NLP (MAT-PRD-007)

## 1. Critério de Priorização do Time de Produto (Score de Impacto)
O time de Produto utiliza os clusters de reclamação NLP (MongoDB) cruzados com os KPIs financeiros da camada Gold (`kpi_category_risk`, `kpi_state_logistics`) e importância SHAP para priorizar o roadmap trimestral com base em 3 eixos:
1. **Volume de Detratores Impactados** (contagem mensal de pedidos com `is_churn_risk = 1`).
2. **GMV em Risco** (receita associada a categorias/rotas com taxa de detração acima da média de `14,95%`).
3. **Alavancagem Estrutural** (capacidade de resolver na raiz via produto/UX em vez de custo recorrente de cupons).

## 2. Iniciativas Prioritárias Mapeadas no Roadmap Atual

| Prioridade | Iniciativa de Produto | Dor Principal (Dados EDA + NLP) | Métrica Alvo (North Star) |
| :---: | :--- | :--- | :--- |
| **P0** | **Motor de Alerta Proativo D+0 / D+2** | `delivery_delay` (**6.929** reclamações NLP); após `+2d` detração salta de `15,3%` para `46,2%` | Reduzir taxa de detratores em pedidos atrasados de 0–5d em **-25%** |
| **P0** | **UX de Checkout e Rastreamento Multi-Pacote** | `wrong_or_missing_item` (**6.063** reclamações NLP); pedidos com `2+ itens` têm risco de `26,4%` a `36,2%` | Reduzir chamados de "entrega incompleta" em pedidos multi-seller em **-40%** |
| **P1** | **Recalibração Dinâmica de Prazo por UF e Seller** | **RJ** (`12.852` pedidos, `20,9%` risco, `13,5%` atraso mesmo a 487 km) e rotas NE/N (`> 1.500 km`) | Diminuir taxa global de atraso de `8,11%` para **< 5,5%** |
| **P1** | **Painel de Saúde e Curadoria Automática de Sellers** | **42 sellers críticos** (`>= 25%` risco) geram `1.388` pedidos detratores; sentimento histórico do seller é **Top 8 no SHAP** | Reduzir concentração de detratores nos top 5% piores sellers em **-35%** |
| **P2** | **Download em 1 Clique da DANFE / NF-e no Pedido** | `invoice_or_billing` (**733** reclamações NLP, 260 menções diretas a "nota fiscal") | Zerar tickets manuais de segunda via de Nota Fiscal em **90 dias** |

## 3. Foco por Categorias Críticas de Catálogo
- **Alta taxa de risco (qualidade / embalagem / volume)**: `moveis_escritorio` (`22,70%` risco, nota `3,62`), `audio` (`21,57%`), `casa_conforto` (`18,50%`) → exigir padrão mínimo de embalagem reforçada, fotos reais obrigatórias e checklist de peças antes do despacho.
- **Alto impacto em GMV**: `cama_mesa_banho` (`9.328` pedidos, R$ 1,24M, `16,65%` risco) e `informatica_acessorios` (`6.670` pedidos, R$ 1,06M, `16,13%` risco) → validar tabela de dimensões/compatibilidade técnica no anúncio para reduzir devoluções por expectativa divergente.
