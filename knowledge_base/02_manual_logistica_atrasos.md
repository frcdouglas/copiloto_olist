---
doc_id: MAN-LOG-002
title: Manual de Operações Logísticas, Atrasos e Rotas Críticas
doc_type: manual
department: logistics
applies_to_complaint: delivery_delay,freight_or_price
max_discount_pct: 15
updated_at: 2026-12-01
---

# Manual de Operações Logísticas, Atrasos e Rotas Críticas (MAN-LOG-002)

## 1. Gatilho Proativo de Atraso (Janela de Ouro D+0 a D+2)
Análises históricas do marketplace mostram que entregas até `+2 dias` após o prazo estimado ainda mantêm taxa de detratores em `15,3%`, mas entre `+2` e `+5 dias` a detração salta para `46,2%` e ultrapassa `73,9%` após `+5 dias`.

### Protocolo Escalonado por Dias de Atraso (`delivery_delay_days`)
1. **Pré-Atraso (D-1 sem atualização de rastreio há > 72h)**: enviar notificação automática por e-mail/WhatsApp informando o último ponto de passagem e acionar transportadora.
2. **Atraso Leve (D+0 a D+2)**: disparar comunicação proativa de transparência com nova data realista (+3 dias úteis de margem) e ativar o playbook `RET-MED-05` para clientes de risco médio ou `RET-HIGH-10` para risco alto.
3. **Atraso Moderado (D+3 a D+5)**: escalonar ticket automaticamente para o time de Logística Nível 2, abrir protocolo de prioridade nos Correios/transportadora parceira e oferecer **reembolso do frete** (até R$ 60,00) + cupom conforme `POL-RET-001`.
4. **Atraso Severo (`> +5 dias`) ou Extravio Confirmado (`> +10 dias` sem movimentação)**: oferecer ao cliente escolha imediata entre **reenvio expresso via seller alternativo** (sem custo) ou **reembolso integral imediato em 24h úteis**, mais cupom de desculpas da faixa `high`.

## 2. Corredores Logísticos Críticos (RJ e Rotas > 1.500 km)
- **Rio de Janeiro (RJ)**: apesar da distância média curta (`~487 km`), o RJ concentra taxa elevada de atrasos (`13,5%`) e restrições de entrega domiciliar em áreas de risco.
  - *Contorno operacional*: para CEPs com restrição nos Correios no RJ, oferecer retirada assistida em agência/ponto parceiro ou rotear pedidos prioritários via transportadora privada regional, adicionando +2 dias úteis de margem no prazo exibido no checkout.
- **Rotas Longas (Nordeste e Norte — AL, MA, SE, CE, PA, BA, PI)**: distância média acima de `1.500 km` e prazo real médio entre `19` e `25 dias`.
  - *Contorno operacional*: priorizar sellers com estoque regional mais próximo no ranqueamento de busca e nunca exibir prazos otimistas sem folga mínima de 3 dias úteis.

## 3. SLA de Postagem do Vendedor (`carrier_handoff_days`)
- O prazo máximo contratual para o seller despachar o pedido à transportadora após aprovação do pagamento é de **2 dias úteis (48 horas)**.
- Se `carrier_handoff_days > 3 dias`, o atraso é atribuído à operação do vendedor (e não à transportadora), gerando penalidade automática no score do seller (`PBK-SEL-004`).
