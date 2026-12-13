---
doc_id: POL-VIP-008
title: Política de Retenção para Clientes Recorrentes e Alto Ticket (VIP)
doc_type: policy
department: customer_success
applies_to_complaint: delivery_delay,wrong_or_missing_item,damaged_or_defective,product_quality,invoice_or_billing,freight_or_price,seller_or_support
max_discount_pct: 20
updated_at: 2026-12-01
---

# Política de Retenção para Clientes Recorrentes e Alto Ticket (POL-VIP-008)

## 1. Critérios de Elegibilidade VIP / Recorrente
No marketplace Olist, clientes que realizam mais de uma compra representam uma parcela altamente valiosa (`~6,4%` do volume total de pedidos). Perder um cliente recorrente ou um comprador de alto ticket gera impacto desproporcional no LTV (Lifetime Value).

Um cliente entra automaticamente no fluxo **VIP / Prioritário** quando atender a **qualquer um** destes critérios (disponíveis em `gold.mart_customer_serving`):
- **`lifetime_orders_count >= 2`** (cliente recorrente).
- **`lifetime_total_spend >= R$ 400,00`** ou pedido atual **`total_order_value >= R$ 300,00`**.
- **Queda abrupta de ticket ou reincidência negativa**: cliente recorrente com `customer_prior_detractor_rate > 0` ou queda significativa de gasto nos últimos 90 dias (`customer_spend_delta_vs_prior_avg < -100`).

## 2. Benefícios e Tratamento Diferenciado
1. **Fila Expressa de CS Sênior**: SLA máximo de resposta de **2 horas úteis** (em vez de 24h) com atendimento humano dedicado (concierge) em qualquer caso de `risk_tier = high`.
2. **Reenvio ou Reembolso Antecipado (*Trust First*)**: em casos de atraso > 5 dias, avaria ou item faltante, liberar reenvio expresso ou crédito imediato em conta **antes** da conclusão da logística reversa (limite até R$ 500,00 sem aprovação gerencial).
3. **Teto de Retenção Expandido (`RET-VIP-20`)**: elegível a cupom de **20% de desconto (teto R$ 120,00)** ou **3 fretes grátis** nos próximos 90 dias, conforme `POL-RET-001`.
4. **Monitoramento Pós-Resolução (Follow-up D+7)**: após encerrar a ocorrência, o time de CS realiza verificação ativa em 7 dias para confirmar satisfação e incentivar a recompra com segurança.
