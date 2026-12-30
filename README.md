# Detecção de Fraudes em Transações com Cartão de Crédito

Projeto do lab "Detecção de Anomalias em Transações em Python" (DIO).
O objetivo é treinar modelos em Python para detectar fraudes em transações
reais de cartão de crédito.

## O problema

O dataset tem 284.807 transações, e só 0,17% são fraude. Com esse
desequilíbrio, a acurácia engana: um modelo que nunca acusasse fraude
acertaria 99,83% e não pegaria nenhuma fraude. Por isso a avaliação aqui
é feita sobre a classe fraude, com recall, precisão e F1 — e o recall
é o critério principal, porque o custo de deixar uma fraude passar é
maior que o de um alarme falso.

## Os dados

Fonte pública, lida direto pelo link (o arquivo não está no repositório,
porque passa do limite de 100 MB do GitHub):

https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv

- `Time`: momento da transação
- `Amount`: valor da transação
- `Class`: 1 = fraude, 0 = normal
- `V1` a `V28`: variáveis transformadas por PCA, por privacidade. Não dá
  para saber o que cada uma significa no mundo real.

Preparação:

- `LogAmount = log1p(Amount)`: o valor é muito concentrado em valores
  pequenos, com poucos valores enormes. O log comprime a escala. O `1p`
  existe porque `log(0)` não existe.
- `StandardScaler` em todas as variáveis: deixa tudo na mesma escala
  (média 0, desvio 1).
- Divisão treino/teste 80/20, com `stratify`, para manter a proporção
  de fraude nos dois conjuntos. Teste: 56.962 transações, 98 fraudes.

## Os modelos

Métricas da classe fraude (precisão / recall / F1):

| Modelo | Precisão | Recall | F1 |
| --- | --- | --- | --- |
| Regressão logística (baseline) | 0,83 | 0,64 | 0,72 |
| Random Forest | 0,96 | 0,76 | 0,85 |
| XGBoost | 0,86 | 0,80 | 0,83 |
| Random Forest ajustada (final) | 0,81 | 0,81 | 0,81 |

A regressão logística é o ponto de referência: simples, e o resto precisa
ganhar dela para valer a pena. A Random Forest sem ajuste teve a melhor
precisão (0,96) e o melhor F1 (0,85). O XGBoost teve o melhor recall
entre os três primeiros (0,80).

## O limiar

Testei baixar o limiar de decisão de 0,5 para 0,3 no XGBoost, para tentar
pegar mais fraudes. O recall não subiu (ficou em 0,80) e a precisão caiu
um pouco (0,86 para 0,85). Não valeu a pena.

No modelo final, a Random Forest ajustada, fiz a varredura completa do
limiar:

| Limiar | Precisão | Recall | F1 |
| --- | --- | --- | --- |
| 0,5 | 0,81 | 0,81 | 0,81 |
| 0,45 | 0,74 | 0,83 | 0,78 |
| 0,4 | 0,67 | 0,85 | 0,75 |
| 0,35 | 0,64 | 0,86 | 0,73 |
| 0,3 | 0,54 | 0,87 | 0,67 |
| 0,25 | 0,45 | 0,89 | 0,60 |
| 0,2 | 0,36 | 0,90 | 0,51 |

Baixar o limiar pega mais fraudes, sim: em 0,2 o recall chega a 0,90
(88 das 98 fraudes, contra 79 em 0,5). Mas o preço é alto: a precisão
cai para 0,36, ou seja, quase 2 em cada 3 alarmes são falsos. Em 0,4,
por exemplo, o modelo pega 4 fraudes a mais que em 0,5, mas os alarmes
falsos mais que dobram. Por isso mantive o limiar 0,5: é o melhor
equilíbrio, com o maior F1 (0,81).

## O modelo final

Random Forest ajustada com GridSearchCV (busca por recall):
`max_depth=10`, `n_estimators=100`, `class_weight='balanced'`.
No teste: precisão 0,81, recall 0,81, F1 0,81 — pegou 79 das 98 fraudes,
o melhor recall de todos os modelos. Foi escolhida como modelo final
pelo critério do projeto: recall.

Curvas do modelo final: ROC AUC 0,98 e precisão-recall AP 0,81.
A curva de precisão-recall mostra que até uns 80% de recall a precisão
se mantém alta, perto de 0,9, e depois cai forte: pegar as últimas
fraudes custa muitos alarmes falsos.

## Explicabilidade

Importância das variáveis (Random Forest): V10, V4 e V14 no topo, bem
na frente das outras. O valor da compra (`LogAmount`) nem aparece entre
as 10 mais importantes — o que decide é o comportamento da transação,
não o valor.

SHAP (amostra de 500 transações do teste, classe fraude):

- V14 baixo empurra para fraude; V14 alto empurra para normal.
- V4 alto empurra para fraude.
- V12, V10 e V3 baixos empurram para fraude.

Como V1–V28 são PCA, não dá para traduzir isso em uma regra de negócio
("compra de madrugada", por exemplo). O que dá para afirmar é quais
componentes o modelo mais usa e em que direção cada um empurra.

## Como rodar

Abrir `deteccao_fraude.ipynb` no Google Colab e executar todas as células.
O dataset é baixado pelo link a cada execução. É preciso instalar o
XGBoost (`%pip install xgboost`) e o SHAP (`%pip install shap`) — as
células de instalação já estão no notebook.

## O que fiz de diferente do roteiro da Expert

- Testei o limiar 0,3 e mantive o 0,5, com o resultado do teste
  registrado acima.
- Escolhi o modelo final pelo recall, e não pelo F1: a Random Forest
  ajustada, mesmo com F1 menor que a sem ajuste.
- O SHAP foi calculado em uma amostra de 500 transações, e não no teste
  inteiro, porque no conjunto completo demoraria demais.
