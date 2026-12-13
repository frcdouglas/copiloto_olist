---
doc_id: PBK-SEL-004
title: Playbook de Qualidade, SLA e Governança de Sellers
doc_type: playbook
department: marketplace_ops
applies_to_complaint: seller_or_support,product_quality,wrong_or_missing_item,delivery_delay
max_discount_pct: 10
updated_at: 2026-12-01
---

# Playbook de Qualidade, SLA e Governança de Sellers (PBK-SEL-004)

## 1. Métricas de Saúde do Seller (Monitoramento Contínuo)
O risco do marketplace concentra-se fortemente em uma cauda pequena de vendedores: historicamente, cerca de **42 sellers** com volume relevante (`>= 30` pedidos) e taxa de risco `>= 25%` respondem por mais de `1.380` pedidos detratores.

Monitoramos quatro indicadores calculados na camada Gold (`mart_churn_features`):
- **`seller_prior_detractor_rate`**: taxa histórica de pedidos detratores/cancelados.
- **`seller_prior_late_rate`**: taxa histórica de entregas fora do prazo.
- **`seller_prior_avg_sentiment_score`**: polaridade média histórica extraída via Deep Learning NLP (`0,0` negativo a `1,0` positivo).
- **`seller_prior_negative_nlp_rate`**: proporção histórica de comentários classificados como `negative`.

## 2. Matriz de Intervenção por Perfil de Risco do Seller

| Nível | Critério (Mínimo 20 pedidos nos últimos 90d) | Diagnóstico Provável | Ação Obrigatória de Marketplace Ops |
| :--- | :--- | :--- | :--- |
| **Alerta Amarelo** | `detractor_rate` entre `18%` e `24,9%` OU `avg_sentiment_score < 0,60` | Deterioração inicial de operação ou catálogo | Notificação automática no painel do seller com top 3 motivos NLP e prazo de 15 dias para plano de correção. |
| **Crítico — Causa Logística** | `detractor_rate >= 25%` **E** `late_rate >= 18%` | Gargalo de expedição/postagem | Aumentar automaticamente o prazo de manuseio exibido ao cliente em +2 dias úteis e restringir campanhas promocionais até normalização. |
| **Crítico — Causa Qualidade/Separação** | `detractor_rate >= 25%` **E** `late_rate < 15%` | Envio de item errado, avariado, incompleto ou baixa qualidade | **Auditoria imediata de catálogo e embalagem**; pausar os SKUs com maior incidência de `wrong_or_missing_item` / `product_quality` em até 48h. |
| **Bloqueio Preventivo** | `detractor_rate >= 40%` OU `>= 2` denúncias confirmadas de produto falsificado/pirata | Risco severo de dano à marca e chargeback | **Suspensão imediata da loja**, retenção temporária de repasse para cobrir estornos pendentes e migração ativa de pedidos abertos para sellers substitutos. |

## 3. SLA de Atendimento do Seller (`seller_or_support`)
- Toda mensagem de cliente deve ser respondida pelo seller em até **24 horas úteis**.
- Após **48 horas sem resposta**, o suporte central do marketplace assume o atendimento automaticamente, resolve em favor do cliente conforme `POL-TRK-003` e debita o custo operacional na conta do seller.
- **Cancelamento unilateral pelo seller** (ruptura de estoque após pagamento aprovado): gera multa administrativa, rebaixamento no algoritmo de busca por 30 dias e envio automático de cupom `RET-HIGH-10` ao comprador impactado.
