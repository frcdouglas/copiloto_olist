---
doc_id: FAQ-SYS-005
title: FAQ de Problemas Conhecidos — Nota Fiscal, Pagamentos e Rastreamento
doc_type: faq
department: product_support
applies_to_complaint: invoice_or_billing,delivery_delay,wrong_or_missing_item
max_discount_pct: 10
updated_at: 2026-12-01
---

# FAQ de Problemas Conhecidos — Nota Fiscal, Pagamentos e Rastreamento (FAQ-SYS-005)

## 1. Nota Fiscal Ausente ou Não Enviada (`invoice_or_billing`)
A ausência de Nota Fiscal (NF-e) é uma das dores recorrentes identificadas nas reclamações detratoras (mais de 730 ocorrências NLP de faturamento/NF), impedindo acionamento de garantia pelo cliente.

### Causa Conhecida e Contorno Imediato
- **Bug conhecido (SYNC-NF-404)**: em alguns sellers integrados via ERP legado, o XML/DANFE é anexado após a postagem, mas o e-mail automático ao cliente não é disparado.
- **Ação de contorno**:
  1. Consultar a chave de acesso de 44 dígitos no portal interno de expedição (`Order Invoice Lookup`) e enviar o PDF da DANFE ao cliente em até **4 horas úteis**.
  2. Caso o seller não tenha emitido a NF-e em até **48 horas úteis após a entrega**, abrir notificação fiscal obrigatória ao seller e oferecer ao cliente opção de devolução gratuita com reembolso integral se a garantia exigir NF imediata.

## 2. Divergência de Status no Rastreamento (Marcado como Entregue sem Recebimento)
- **Bug conhecido (TRACK-STATUS-02)**: em entregas pelos Correios ou portarias de condomínio, o status pode mudar para `delivered` antes da entrega física ao destinatário ou quando recebido por terceiros/vizinhos.
- **Ação de contorno**:
  1. Solicitar comprovante de assinatura (AR digital) à transportadora (SLA de 48h úteis) e orientar o cliente a verificar portaria/recepção.
  2. Se a transportadora não comprovar entrega ao destinatário em **5 dias úteis**, tratar automaticamente como extravio (`MAN-LOG-002`) com reenvio expresso ou estorno integral imediato.

## 3. Pedidos Multi-Item Mostrando Apenas 1 Código de Rastreio
- **Bug conhecido (UI-MULTI-07)**: no painel web antigo do comprador, pedidos com `distinct_sellers_count >= 2` exibem em destaque apenas o primeiro código de rastreio, fazendo o cliente acreditar que o restante do pedido não foi enviado.
- **Ação de contorno**: o agente de CS ou Copiloto deve listar explicitamente **todos os sub-pedidos e códigos de rastreio por seller** na mensagem ao cliente e sinalizar o caso no backlog de Produto (`MAT-PRD-007`).

## 4. Problemas com Pagamento, Boleto e Estorno (`invoice_or_billing`)
- **Aprovação de boleto (`approval_hours`)**: compensação bancária leva até **2 dias úteis (48h)**; pedidos cancelados automaticamente após 3 dias por expiração de boleto podem ser refeitos preservando cupom anterior se o estoque estiver disponível.
- **Prazo de estorno**:
  - Cartão de crédito: cancelamento enviado à adquirente em até **24h úteis**, refletindo em 1 a 2 faturas conforme fechamento do banco emissor (sempre enviar carta de cancelamento com código NSU ao cliente).
  - Boleto / PIX / Voucher: crédito em conta corrente ou carteira digital em até **3 dias úteis** após confirmação dos dados bancários.
