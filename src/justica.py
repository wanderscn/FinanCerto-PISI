
from pathlib import Path

import numpy as np
import pandas as pd

from fairlearn.metrics import (
    MetricFrame,
    selection_rate,
    false_positive_rate
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


RAIZ_PROJETO = Path(__file__).resolve().parent.parent
PASTA_METRICAS = RAIZ_PROJETO / "resultados" / "metricas"

PASTA_METRICAS.mkdir(parents=True, exist_ok=True)


def calcular_metricas_por_grupo(y_real, y_previsto, grupos):
    metricas = {
        "Accuracy": accuracy_score,
        "Precision": lambda y, p: precision_score(
            y, p, zero_division=0
        ),
        "Recall": lambda y, p: recall_score(
            y, p, zero_division=0
        ),
        "F1-Score": lambda y, p: f1_score(
            y, p, zero_division=0
        ),
        "Taxa de positivos": selection_rate,
        "Taxa de falsos positivos": false_positive_rate
    }

    resultado = MetricFrame(
        metrics=metricas,
        y_true=y_real,
        y_pred=y_previsto,
        sensitive_features=grupos
    )

    return resultado.by_group


def executar_justica():
    df_previsoes = pd.read_csv(
        PASTA_METRICAS / "previsoes_teste.csv"
    )

    df_atributos = pd.read_csv(
        PASTA_METRICAS / "atributos_justica.csv"
    )

    y_real = df_previsoes["TARGET_REAL"]
    y_previsto = df_previsoes["PREVISAO_RANDOM_FOREST"]

    resultado_genero = calcular_metricas_por_grupo(
        y_real,
        y_previsto,
        df_atributos["CODE_GENDER"]
    )

    resultado_genero.to_csv(
        PASTA_METRICAS / "justica_genero.csv"
    )

    faixas_etarias = pd.cut(
        df_atributos["IDADE"],
        bins=[0, 25, 35, 45, 55, np.inf],
        labels=[
            "Até 25",
            "26-35",
            "36-45",
            "46-55",
            "Acima de 55"
        ],
        include_lowest=True
    )

    resultado_idade = calcular_metricas_por_grupo(
        y_real,
        y_previsto,
        faixas_etarias
    )

    resultado_idade.to_csv(
        PASTA_METRICAS / "justica_idade.csv"
    )

    distribuicao_idade = pd.DataFrame({
        "Faixa etária": faixas_etarias,
        "Caso real": y_real.to_numpy(),
        "Caso previsto": y_previsto.to_numpy()
    })

    resumo_idade = distribuicao_idade.groupby(
        "Faixa etária",
        observed=False
    ).agg(
        Total=("Caso real", "count"),
        Casos_reais=("Caso real", "sum"),
        Casos_previstos=("Caso previsto", "sum")
    )

    resumo_idade["Percentual"] = (
        resumo_idade["Total"] /
        resumo_idade["Total"].sum() * 100
    )

    resumo_idade.to_csv(
        PASTA_METRICAS / "distribuicao_por_idade.csv"
    )

    print("Análise de justiça concluída!")

    print("\nMétricas por gênero:")
    print(resultado_genero)

    print("\nMétricas por faixa etária:")
    print(resultado_idade)

    print("\nDistribuição por faixa etária:")
    print(resumo_idade)


if __name__ == "__main__":
    executar_justica()
