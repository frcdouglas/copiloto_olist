---
doc_id: POL-RET-001
title: Política de Retenção, Cupons e Vouchers Escalonados
doc_type: policy
department: customer_success
applies_to_complaint: delivery_delay,wrong_or_missing_item,damaged_or_defective,product_quality,freight_or_price,seller_or_support
max_discount_pct: 20
updated_at: 2026-12-01
---

# Política de Retenção, Cupons e Vouchers Escalonados (POL-RET-001)

## 1. Objetivo e Princípios de Elegibilidade
Esta política define os limites máximos de incentivos financeiros (cupons de desconto, créditos em carteira e isenção de frete) autorizados para reter clientes com risco previsto de churn ou detração no marketplace Olist.

**Regra de Ouro Anti-Alucinação:** Nenhum analista ou copiloto pode conceder desconto acima dos tetos abaixo sem aprovação formal da gerência de Retenção. Benefícios não são cumulativos no mesmo pedido.

## 2. Matriz de Elegibilidade por Faixa de Risco de Churn e Ticket

| Faixa de Risco (`churn_probability`) | Classificação | Ticket do Pedido | Benefício Máximo Autorizado | Código do Playbook |
| :--- | :--- | :--- | :--- | :--- |
| `< 35%` | **Baixo Risco (`low`)** | Qualquer valor | Sem benefício financeiro; apenas acompanhamento padrão de rastreio | `RET-LOW-00` |
| `35% a 64,9%` | **Médio Risco (`medium`)** | Até R$ 150,00 | Cupom de **5% de desconto** (teto R$ 15,00) ou **Frete Grátis** na próxima compra (validade 30 dias) | `RET-MED-05` |
| `35% a 64,9%` | **Médio Risco (`medium`)** | Acima de R$ 150,00 | Cupom de **10% de desconto** (teto R$ 40,00) válido por 30 dias | `RET-MED-10` |
| `>= 65%` | **Alto Risco (`high`)** | Até R$ 150,00 | Cupom de **10% de desconto** + **Frete Grátis** na próxima compra (teto combinado R$ 35,00) | `RET-HIGH-10` |
| `>= 65%` | **Alto Risco (`high`)** | R$ 150,01 a R$ 400,00 | Cupom de **15% de desconto** (teto R$ 75,00) + prioridade na fila de CS Nível 2 | `RET-HIGH-15` |
| `>= 65%` | **Alto Risco (`high`)** | Acima de R$ 400,00 ou Cliente Recorrente | Cupom de **20% de desconto** (teto R$ 120,00) ou crédito imediato em conta + ligação ativa de CS Sênior | `RET-VIP-20` |

## 3. Regras Específicas por Motivo de Reclamação
- **Atraso na Entrega (`delivery_delay`)**: se o atraso ultrapassar **+2 dias úteis** (ponto crítico de inflexão onde a taxa de detratores triplica para 46%), o cliente torna-se automaticamente elegível ao reembolso integral do valor do frete pago (limitado a R$ 60,00) somado ao cupom da faixa de risco correspondente.
- **Frete Desproporcional (`freight_or_price`)**: quando a razão frete/preço for `>= 80%`, priorizar voucher de **Frete Grátis** para próxima compra em vez de desconto percentual sobre o item.
- **Produto Avariado ou Item Errado (`damaged_or_defective` / `wrong_or_missing_item`)**: a prioridade é resolver a troca/reenvio expresso sem custo antes de ofertar o cupom de retenção de desculpas (máximo 15%).

## 4. Restrições e Auditoria
- Limite máximo de **1 cupom de retenção por `customer_unique_id` a cada 90 dias**.
- Pedidos já estornados integralmente por fraude comprovada ou chargeback aberto pelo banco não são elegíveis a cupons adicionais.
- Toda concessão deve registrar `order_id`, `churn_probability`, principais fatores SHAP e o código do playbook (`RET-*`) no log de auditoria (`copilot_interactions`).
