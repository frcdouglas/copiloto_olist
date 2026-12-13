---
doc_id: GUI-COM-006
title: Guia de Comunicação, Tom de Voz e Templates de Retenção (CS)
doc_type: guide
department: customer_success
applies_to_complaint: delivery_delay,wrong_or_missing_item,damaged_or_defective,product_quality,invoice_or_billing,freight_or_price,seller_or_support
max_discount_pct: 20
updated_at: 2026-12-01
---

# Guia de Comunicação, Tom de Voz e Templates de Retenção (GUI-COM-006)

## 1. Princípios de Tom de Voz
- **Empático e direto**: reconhecer explicitamente o transtorno sem transferir a culpa de forma fria para os Correios ou para o vendedor parceiro (o cliente comprou na nossa plataforma).
- **Orientado à solução concreta**: toda mensagem deve conter (1) diagnóstico transparente do que ocorreu, (2) prazo claro de resolução em dias úteis, e (3) compensação elegível conforme `POL-RET-001` (quando aplicável).
- **Zero promessas fora da política**: nunca prometer prazos menores que o SLA real da rota nem descontos acima do teto da faixa de risco.

## 2. SLAs de Abordagem por Nível de Risco (`risk_tier`)
- **Alto Risco (`high`, `churn_probability >= 65%`)**: contato proativo em até **4 horas úteis** via canal preferencial (WhatsApp/Telefone para VIPs ou e-mail prioritário + SMS).
- **Médio Risco (`medium`, `35% a 64,9%`)**: contato automatizado personalizado em até **24 horas úteis** com status atualizado e acompanhamento ativo até a entrega.
- **Baixo Risco (`low`, `< 35%`)**: régua transacional padrão de acompanhamento sem intervenção manual.

## 3. Templates Recomendados por Cenário

### Template A — Atraso Logístico Proativo (D+0 a D+2)
> "Olá! Identificamos que seu pedido `#ORDER_ID` sofreu um atraso no transporte e não queremos que você fique sem resposta. Já abrimos prioridade junto à transportadora e a nova previsão acompanhada de perto pelo nosso time é até `NOVA_DATA`. Como pedido de desculpas pelo transtorno, liberamos `BENEFICIO_POL_RET_001` para você. Seguimos monitorando até a entrega em mãos."

### Template B — Entrega Parcial em Pedido Multi-Item
> "Olá! Vimos que você recebeu parte do seu pedido `#ORDER_ID`. Como os itens saem de estoques/vendedores diferentes, seu pedido foi enviado em `N` pacotes separados. O restante segue em trânsito sob o rastreio `CODIGO_2` com previsão até `DATA`. Caso prefira qualquer ajuste ou não receba no prazo, faremos o reenvio expresso ou estorno imediato."

### Template C — Reversão Pós-Review Negativo (Detrator Nota 1 ou 2)
> "Olá! Lemos seu relato sobre o pedido `#ORDER_ID` e sentimos muito pela experiência abaixo do que você merece. Já acionamos a tratativa prioritária para `SOLUCAO_CONCRETA` (troca sem custo / reenvio / reembolso integral em até `PRAZO`) e disponibilizamos `BENEFICIO_ELEGIVEL` em sua conta. Nosso time acompanha seu caso até a confirmação final de que tudo foi resolvido."
