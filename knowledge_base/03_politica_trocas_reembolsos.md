---
doc_id: POL-TRK-003
title: Política de Trocas, Devoluções, Itens Faltantes e Avarias
doc_type: policy
department: operations
applies_to_complaint: wrong_or_missing_item,damaged_or_defective,product_quality
max_discount_pct: 15
updated_at: 2026-12-01
---

# Política de Trocas, Devoluções, Itens Faltantes e Avarias (POL-TRK-003)

## 1. Pedidos Multi-Item e Entrega Parcial (`wrong_or_missing_item`)
Pedidos com `2 ou mais itens` apresentam risco de detração entre `26,4%` e `36,2%` (até 2,8x maior que pedidos de 1 item), frequentemente porque itens de múltiplos vendedores ou estoques chegam em pacotes separados sem comunicação clara.

### Fluxo de Diagnóstico Obrigatório
1. **Verificar `distinct_sellers_count` e códigos de rastreio**: se o pedido tiver mais de 1 vendedor ou mais de 1 etiqueta de envio, confirmar se o segundo pacote ainda está em trânsito antes de abrir ocorrência de extravio. Enviar imediatamente ao cliente a tabela com o rastreio individual de cada volume.
2. **Item faltante confirmado em envio único (mesmo seller)**:
   - Se o valor do item faltante for **até R$ 80,00**: aprovar **reenvio imediato ou estorno parcial automático** sem exigir devolução do restante do pedido (fast-track em até 24h).
   - Se o valor for **acima de R$ 80,00**: acionar acareação com o seller (SLA de 48h úteis) e garantir reenvio expresso ou reembolso proporcional + cupom `RET-HIGH-10`.
3. **Produto enviado errado (cor, voltagem, tamanho ou modelo trocado)**:
   - Gerar código de postagem reversa gratuito (logística reversa Correios ou coleta domiciliar para itens > 15 kg) em até 4 horas úteis.
   - Assim que o código de postagem for bipado na agência, liberar imediatamente o reenvio do item correto ou estorno integral (não esperar a chegada de volta ao seller).

## 2. Produto Avariado ou com Defeito (`damaged_or_defective`)
- **Prazo legal e estendido**: até 7 dias corridos para arrependimento (CDC) e até **30 dias corridos** para troca simplificada de produtos com avaria no transporte ou defeito funcional.
- **Evidência mínima**: 1 foto da embalagem/avaria ou vídeo curto de 10 segundos para defeito técnico.
- **Fast-track de baixa fricção**: para itens com preço **abaixo de R$ 60,00** com foto clara de quebra no transporte, aplicar política *Keep-or-Discard* (reembolso ou reenvio imediato sem exigir devolução física do item quebrado), reduzindo custo de frete reverso e revertendo detratores.
- **Itens volumosos/pesados** (ex.: `moveis_escritorio`, `moveis_decoracao`, `casa_conforto`): acionar coleta domiciliar agendada em até 5 dias úteis e oferecer opção de abatimento parcial (até 25% do valor do item) caso o cliente aceite ficar com o produto com avaria estética leve.

## 3. Produto Diferente do Anúncio ou Baixa Qualidade (`product_quality`)
- Garantir devolução gratuita em até 7 dias sem questionamento e reembolso integral (incluindo frete original).
- Se o relato mencionar **produto falsificado ou pirata** (ex.: cartuchos, eletrônicos, perfumes, relógios): abrir bloqueio imediato do anúncio (`PBK-SEL-004`), reembolsar 100% sem exigir devolução ao seller suspeito e conceder voucher `RET-HIGH-15` para recuperar a confiança do comprador.
