# FinanCerto — Análise de Padrões Financeiros e Previsão de Risco de Inadimplência

Projeto desenvolvido para a disciplina de Projeto Integrador de Sistemas de Informação III (PISI3), com o objetivo de aplicar técnicas de Ciência de Dados e Machine Learning na identificação de padrões financeiros e na previsão de risco de inadimplência.

## Sobre o projeto

O FinanCerto utiliza dados do conjunto **Home Credit Default Risk**, disponibilizado no Kaggle, para investigar como características socioeconômicas e financeiras podem estar relacionadas à dificuldade de pagamento de empréstimos.

O projeto reúne análise exploratória de dados, redução de dimensionalidade, clusterização, classificação, explicabilidade e avaliação de justiça algorítmica. Os resultados são apresentados em um dashboard interativo desenvolvido com Python e Dash.

> **Importante:** o modelo foi desenvolvido com dados históricos da Home Credit. Suas previsões são experimentais e não representam uma avaliação financeira real de usuários brasileiros.

## Objetivo

Investigar como técnicas de Machine Learning podem identificar padrões financeiros e prever situações de risco de inadimplência, contribuindo para a compreensão dos fatores associados à dificuldade de pagamento.

## Tecnologias utilizadas

- Python
- Pandas e NumPy
- Matplotlib e Seaborn
- Scikit-learn
- HDBSCAN
- SHAP
- Fairlearn
- Plotly
- Dash
- Jupyter Notebook
- Joblib

## Base de dados

Foi utilizada a base **Home Credit Default Risk**, disponibilizada no Kaggle.

A base original possui:
- 307.511 registros;
- 122 colunas;
- variável-alvo `TARGET`, que identifica registros com ou sem dificuldade de pagamento.

A variável `TARGET` é interpretada da seguinte forma:

- `0`: registro sem dificuldade de pagamento indicada pela variável-alvo.
- `1`: registro com dificuldade de pagamento indicada pela variável-alvo.

A base passou por seleção de variáveis, tratamento de valores ausentes e preparação para as etapas de análise e modelagem.

**Fonte:** [Home Credit Default Risk — Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk)

## Etapas desenvolvidas

### 1. Análise Exploratória de Dados (EDA)

Foram analisadas as características da base, incluindo:
- Distribuição da variável-alvo;
- Valores ausentes;
- Registros duplicados;
- Distribuição de idade e renda;
- Características de crédito;
- Diferenças entre os grupos da variável `TARGET`.

### 2. Pré-processamento

Foram realizadas:
- Seleção de variáveis relevantes;
- Tratamento de valores ausentes;
- Codificação de variáveis categóricas;
- Padronização de variáveis numéricas;
- Preparação dos dados para os algoritmos.

### 3. Redução de dimensionalidade

Foi aplicada a técnica PCA (Principal Component Analysis) para reduzir a quantidade de dimensões e preservar parte significativa da variância dos dados.

Foram utilizados 17 componentes principais, preservando aproximadamente 82,81% da variância.

### 4. Clusterização

Foram utilizados dois algoritmos:

- **K-Means:** avaliação de diferentes quantidades de clusters, utilizando métricas como inércia e Silhouette.
- **HDBSCAN:** identificação de agrupamentos com diferentes densidades, incluindo a identificação de ruídos.

No K-Means, a melhor Silhouette observada foi aproximadamente 0,2053, com 12 clusters.

No HDBSCAN, foram identificados 42 clusters e registros classificados como ruído. A Silhouette foi calculada considerando os registros não classificados como ruído.

### 5. Classificação

Foram desenvolvidos e comparados dois algoritmos:

- Regressão Logística;
- Random Forest.

A avaliação considerou:
- Accuracy;
- Precision;
- Recall;
- F1-Score;
- ROC-AUC;
- Validação cruzada;
- Comparação entre treino e teste;
- Análise de overfitting.

Resultados obtidos no conjunto de teste:

| Métrica | Regressão Logística | Random Forest |
|---|---:|---:|
| Accuracy | 0,5894 | 0,7216 |
| Precision | 0,1173 | 0,1397 |
| Recall | 0,6260 | 0,4745 |
| F1-Score | 0,1975 | 0,2158 |
| ROC-AUC | 0,6466 | 0,6575 |

Os resultados mostram que os modelos apresentam limitações na identificação dos casos de inadimplência, especialmente em relação à precisão. A análise também identificou sinais de overfitting no Random Forest.

### 6. Explicabilidade com SHAP

Foi utilizada a biblioteca SHAP para interpretar as decisões do modelo Random Forest.

Foram produzidas análises:
- Importância global das variáveis;
- Distribuição das contribuições;
- Explicação de uma previsão individual.

Entre as variáveis com maior importância global estão tempo de emprego, idade, valor do bem e valor da parcela.

Os valores SHAP representam contribuições para a saída do modelo e não devem ser interpretados como relações causais.

### 7. Justiça algorítmica

Foram avaliadas diferenças de desempenho entre grupos, considerando:
- Gênero;
- Faixas etárias.

Foram analisadas métricas como Accuracy, Precision, Recall, F1-Score, taxa de positivos e taxa de falsos positivos.

O objetivo é identificar possíveis disparidades no comportamento do modelo. Diferenças entre grupos, isoladamente, não comprovam discriminação.

### 8. Dashboard interativo

Foi desenvolvida uma aplicação web utilizando Dash e Plotly para apresentar os resultados do projeto.

O dashboard reúne:
- Visão geral;
- Análise exploratória;
- Comparação dos modelos;
- Resultados da clusterização;
- Justiça algorítmica;
- Explicabilidade com SHAP;
- Área de previsão individual em desenvolvimento e validação.

## Estrutura do projeto

```text
PISI3/
│
├── assets/
│   ├── style.css
│   ├── shap_beeswarm.png
│   ├── shap_importancia.png
│   └── shap_local.png
│
├── dados/
│   ├── original/
│   └── processados/
│
├── modelos/
│   ├── kmeans.pkl
│   ├── pca.pkl
│   ├── pca_reduzido.pkl
│   ├── preprocessador.pkl
│   ├── preprocessador_classificacao.pkl
│   ├── random_forest.pkl
│   └── regressao_logistica.pkl
│
├── notebooks/
│   └── 01_analise_exploratoria.ipynb
│
├── resultados/
│   ├── graficos/
│   └── metricas/
│
├── src/
│   ├── __init__.py
│   ├── preprocessamento.py
│   ├── clusterizacao.py
│   ├── classificacao.py
│   ├── explicabilidade.py
│   └── justica.py
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Como executar o projeto

### 1. Clonar o repositório

```bash
git clone URL_DO_REPOSITORIO
cd PISI3
```

### 2. Criar um ambiente virtual

No Windows:

```powershell
python -m venv .venv
```

Ativar:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Instalar as dependências

```bash
pip install -r requirements.txt
```

### 4. Disponibilizar os arquivos necessários

Coloque a base original em:

```text
dados/original/application_train.csv
```

Os arquivos processados, modelos salvos e resultados utilizados pelo dashboard também precisam estar disponíveis nas respectivas pastas.

### 5. Executar o dashboard

```bash
python app.py
```

Acesse no navegador:

```text
http://127.0.0.1:8050
```

## Organização dos resultados

Os arquivos gerados durante o desenvolvimento ficam organizados em:

- `resultados/graficos/`: visualizações da análise e dos modelos.
- `resultados/metricas/`: métricas, comparações e resultados das avaliações.
- `modelos/`: modelos treinados e objetos de pré-processamento.
- `dados/processados/`: bases preparadas para as etapas do projeto.


## Autor

Wanderson Mendonça - UFRPE
