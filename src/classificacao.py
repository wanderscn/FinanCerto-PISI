
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from src.preprocessamento import carregar_dados, preparar_dados


RAIZ_PROJETO = Path(__file__).resolve().parent.parent
PASTA_MODELOS = RAIZ_PROJETO / "modelos"
PASTA_METRICAS = RAIZ_PROJETO / "resultados" / "metricas"

PASTA_MODELOS.mkdir(parents=True, exist_ok=True)
PASTA_METRICAS.mkdir(parents=True, exist_ok=True)


def calcular_metricas(y_real, previsoes, probabilidades):

    return {
        "Accuracy": accuracy_score(y_real, previsoes),
        "Precision": precision_score(
            y_real, previsoes, zero_division=0
        ),
        "Recall": recall_score(
            y_real, previsoes, zero_division=0
        ),
        "F1-Score": f1_score(
            y_real, previsoes, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_real, probabilidades)
    }


def executar_classificacao():

    print("Carregando dados...")

    df = carregar_dados()
    df_selecionado = preparar_dados(df)

    variaveis_modelo = [
        "IDADE",
        "DAYS_EMPLOYED",
        "AMT_INCOME_TOTAL",
        "AMT_CREDIT",
        "AMT_ANNUITY",
        "AMT_GOODS_PRICE",
        "CNT_CHILDREN",
        "CNT_FAM_MEMBERS",
        "EMPREGO_NAO_INFORMADO",
        "NAME_INCOME_TYPE",
        "NAME_EDUCATION_TYPE",
        "NAME_FAMILY_STATUS"
    ]

    X = df_selecionado[variaveis_modelo].copy()
    y = df_selecionado["TARGET"].copy()

    atributos_justica = df_selecionado[
        ["IDADE", "CODE_GENDER"]
    ].copy()

    X_treino, X_teste, y_treino, y_teste = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    atributos_teste = atributos_justica.loc[X_teste.index].copy()

    variaveis_numericas = [
        "IDADE",
        "DAYS_EMPLOYED",
        "AMT_INCOME_TOTAL",
        "AMT_CREDIT",
        "AMT_ANNUITY",
        "AMT_GOODS_PRICE",
        "CNT_CHILDREN",
        "CNT_FAM_MEMBERS",
        "EMPREGO_NAO_INFORMADO"
    ]

    variaveis_categoricas = [
        "NAME_INCOME_TYPE",
        "NAME_EDUCATION_TYPE",
        "NAME_FAMILY_STATUS"
    ]

    pipeline_numerico = Pipeline([
        ("imputacao", SimpleImputer(strategy="median")),
        ("padronizacao", StandardScaler())
    ])

    pipeline_categorico = Pipeline([
        ("imputacao", SimpleImputer(strategy="most_frequent")),
        ("codificacao", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessador = ColumnTransformer(
        transformers=[
            ("numericas", pipeline_numerico, variaveis_numericas),
            ("categoricas", pipeline_categorico, variaveis_categoricas)
        ],
        sparse_threshold=0
    )

    print("Preparando dados...")

    X_treino_processado = preprocessador.fit_transform(X_treino)
    X_teste_processado = preprocessador.transform(X_teste)

    nomes_variaveis = preprocessador.get_feature_names_out()

    modelo_logistico = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    )

    modelo_floresta = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        max_depth=15,
        min_samples_split=10
    )

    print("Treinando modelos...")

    modelo_logistico.fit(X_treino_processado, y_treino)
    modelo_floresta.fit(X_treino_processado, y_treino)

    modelos = {
        "Regressao Logistica": modelo_logistico,
        "Random Forest": modelo_floresta
    }

    resultados_treino = []
    resultados_teste = []
    resultados_comparacao = []

    previsoes_teste_modelos = {}
    probabilidades_teste_modelos = {}

    for nome, modelo in modelos.items():

        previsoes_treino = modelo.predict(X_treino_processado)
        probabilidades_treino = modelo.predict_proba(
            X_treino_processado
        )[:, 1]

        previsoes_teste = modelo.predict(X_teste_processado)
        probabilidades_teste = modelo.predict_proba(
            X_teste_processado
        )[:, 1]

        metricas_treino = calcular_metricas(
            y_treino,
            previsoes_treino,
            probabilidades_treino
        )

        metricas_teste = calcular_metricas(
            y_teste,
            previsoes_teste,
            probabilidades_teste
        )

        resultados_treino.append({
            "Modelo": nome,
            **metricas_treino
        })

        resultados_teste.append({
            "Modelo": nome,
            **metricas_teste
        })

        resultados_comparacao.append({
            "Modelo": nome,
            "Accuracy_Treino": metricas_treino["Accuracy"],
            "Accuracy_Teste": metricas_teste["Accuracy"],
            "Diferenca_Accuracy": (
                metricas_treino["Accuracy"]
                - metricas_teste["Accuracy"]
            ),
            "F1_Treino": metricas_treino["F1-Score"],
            "F1_Teste": metricas_teste["F1-Score"],
            "Diferenca_F1": (
                metricas_treino["F1-Score"]
                - metricas_teste["F1-Score"]
            ),
            "ROC_AUC_Treino": metricas_treino["ROC-AUC"],
            "ROC_AUC_Teste": metricas_teste["ROC-AUC"],
            "Diferenca_ROC_AUC": (
                metricas_treino["ROC-AUC"]
                - metricas_teste["ROC-AUC"]
            )
        })

        previsoes_teste_modelos[nome] = previsoes_teste
        probabilidades_teste_modelos[nome] = probabilidades_teste

    df_treino = pd.DataFrame(resultados_treino)
    df_teste = pd.DataFrame(resultados_teste)
    df_comparacao = pd.DataFrame(resultados_comparacao)

    df_treino.to_csv(
        PASTA_METRICAS / "metricas_treino.csv",
        index=False
    )

    df_teste.to_csv(
        PASTA_METRICAS / "metricas_teste.csv",
        index=False
    )

    df_comparacao.to_csv(
        PASTA_METRICAS / "comparacao_treino_teste.csv",
        index=False
    )

    # Mantém o arquivo de métricas utilizado anteriormente.

    df_teste.rename(
        columns={"Modelo": "Modelo"}
    ).to_csv(
        PASTA_METRICAS / "metricas_classificacao.csv",
        index=False
    )

    # --------------------------------
    # MATRIZES DE CONFUSAO
    # --------------------------------

    for nome, arquivo in [
        ("Regressao Logistica", "matriz_logistica.csv"),
        ("Random Forest", "matriz_random_forest.csv")
    ]:

        matriz = confusion_matrix(
            y_teste,
            previsoes_teste_modelos[nome]
        )

        pd.DataFrame(
            matriz,
            index=["Real 0", "Real 1"],
            columns=["Previsto 0", "Previsto 1"]
        ).to_csv(PASTA_METRICAS / arquivo)

    # --------------------------------
    # ANALISE DE LIMIARES
    # --------------------------------

    probabilidades_logistica = probabilidades_teste_modelos[
        "Regressao Logistica"
    ]

    limiares = []

    for limite in [0.3, 0.4, 0.5, 0.6]:

        previsoes = (
            probabilidades_logistica >= limite
        ).astype(int)

        limiares.append({
            "Limiar": limite,
            "Accuracy": accuracy_score(y_teste, previsoes),
            "Precision": precision_score(
                y_teste, previsoes, zero_division=0
            ),
            "Recall": recall_score(
                y_teste, previsoes, zero_division=0
            ),
            "F1-Score": f1_score(
                y_teste, previsoes, zero_division=0
            )
        })

    pd.DataFrame(limiares).to_csv(
        PASTA_METRICAS / "analise_limiares.csv",
        index=False
    )

    # --------------------------------
    # PREVISOES DO TESTE
    # --------------------------------

    pd.DataFrame({
        "TARGET_REAL": y_teste.to_numpy(),
        "PREVISAO_LOGISTICA": previsoes_teste_modelos[
            "Regressao Logistica"
        ],
        "PROBABILIDADE_LOGISTICA": probabilidades_teste_modelos[
            "Regressao Logistica"
        ],
        "PREVISAO_RANDOM_FOREST": previsoes_teste_modelos[
            "Random Forest"
        ],
        "PROBABILIDADE_RANDOM_FOREST": probabilidades_teste_modelos[
            "Random Forest"
        ]
    }).to_csv(
        PASTA_METRICAS / "previsoes_teste.csv",
        index=False
    )

    # --------------------------------
    # VALIDACAO CRUZADA
    # --------------------------------

    print("\nExecutando validacao cruzada com 5 divisoes...")

    validacao = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    pontuacoes = {
        "Accuracy": "accuracy",
        "Precision": "precision",
        "Recall": "recall",
        "F1": "f1",
        "ROC_AUC": "roc_auc"
    }

    resultados_cv = []

    for nome, modelo in modelos.items():

        pipeline_cv = Pipeline([
            ("preprocessador", clone(preprocessador)),
            ("modelo", clone(modelo))
        ])

        scores = cross_validate(
            pipeline_cv,
            X_treino,
            y_treino,
            cv=validacao,
            scoring=pontuacoes,
            n_jobs=1,
            return_train_score=False
        )

        resultado = {"Modelo": nome}

        for metrica in pontuacoes:

            valores = scores[f"test_{metrica}"]

            resultado[f"{metrica}_Media"] = valores.mean()
            resultado[f"{metrica}_Desvio"] = valores.std()

        resultados_cv.append(resultado)

    df_cv = pd.DataFrame(resultados_cv)

    df_cv.to_csv(
        PASTA_METRICAS / "validacao_cruzada.csv",
        index=False
    )

    # --------------------------------
    # JUSTICA E SHAP
    # --------------------------------

    atributos_teste.to_csv(
        PASTA_METRICAS / "atributos_justica.csv",
        index=False
    )

    np.save(
        PASTA_METRICAS / "y_teste.npy",
        y_teste.to_numpy()
    )

    np.savez_compressed(
        PASTA_METRICAS / "X_teste_processado.npz",
        X=X_teste_processado
    )

    pd.Series(nomes_variaveis).to_csv(
        PASTA_METRICAS / "nomes_variaveis.csv",
        index=False,
        header=["Variavel"]
    )

    # --------------------------------
    # SALVAR MODELOS
    # --------------------------------

    joblib.dump(
        preprocessador,
        PASTA_MODELOS / "preprocessador_classificacao.pkl"
    )

    joblib.dump(
        modelo_logistico,
        PASTA_MODELOS / "regressao_logistica.pkl"
    )

    joblib.dump(
        modelo_floresta,
        PASTA_MODELOS / "random_forest.pkl"
    )

    # --------------------------------
    # RESULTADOS
    # --------------------------------

    print("\nCLASSIFICACAO CONCLUIDA!")

    print("\nMetricas de treino:")
    print(df_treino.to_string(index=False))

    print("\nMetricas de teste:")
    print(df_teste.to_string(index=False))

    print("\nComparacao treino e teste:")
    print(df_comparacao.to_string(index=False))

    print("\nValidacao cruzada:")
    print(df_cv.to_string(index=False))

    print("\nArquivos salvos em:")
    print(PASTA_METRICAS)


if __name__ == "__main__":
    executar_classificacao()
