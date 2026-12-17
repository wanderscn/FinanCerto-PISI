
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


RAIZ_PROJETO = Path(__file__).resolve().parent.parent

CAMINHO_DADOS = (
    RAIZ_PROJETO
    / "dados"
    / "original"
    / "application_train.csv"
)

PASTA_PROCESSADOS = (
    RAIZ_PROJETO
    / "dados"
    / "processados"
)

PASTA_PROCESSADOS.mkdir(parents=True, exist_ok=True)


def carregar_dados():
    df = pd.read_csv(CAMINHO_DADOS)
    return df


def preparar_dados(df):
    df_preparacao = df.copy()

    df_preparacao["DAYS_EMPLOYED"] = (
        df_preparacao["DAYS_EMPLOYED"].replace(365243, np.nan)
    )

    df_preparacao["IDADE"] = (
        -df_preparacao["DAYS_BIRTH"] / 365
    )

    variaveis_selecionadas = [
        "TARGET",
        "IDADE",
        "DAYS_EMPLOYED",
        "AMT_INCOME_TOTAL",
        "AMT_CREDIT",
        "AMT_ANNUITY",
        "AMT_GOODS_PRICE",
        "NAME_INCOME_TYPE",
        "NAME_EDUCATION_TYPE",
        "NAME_FAMILY_STATUS",
        "CODE_GENDER",
        "CNT_CHILDREN",
        "CNT_FAM_MEMBERS"
    ]

    df_selecionado = df_preparacao[
        variaveis_selecionadas
    ].copy()

    df_selecionado["EMPREGO_NAO_INFORMADO"] = (
        df_selecionado["DAYS_EMPLOYED"].isnull().astype(int)
    )

    variaveis_numericas = [
        "DAYS_EMPLOYED",
        "AMT_GOODS_PRICE",
        "AMT_ANNUITY",
        "CNT_FAM_MEMBERS"
    ]

    for coluna in variaveis_numericas:
        mediana = df_selecionado[coluna].median()

        df_selecionado[coluna] = (
            df_selecionado[coluna].fillna(mediana)
        )

    df_selecionado.to_csv(
        PASTA_PROCESSADOS / "dados_selecionados.csv",
        index=False
    )

    return df_selecionado


def preparar_dados_clusterizacao(df_selecionado):
    y = df_selecionado["TARGET"].copy()

    variaveis_categoricas = [
        "NAME_INCOME_TYPE",
        "NAME_EDUCATION_TYPE",
        "NAME_FAMILY_STATUS",
        "CODE_GENDER"
    ]

    df_categorico = pd.get_dummies(
        df_selecionado[variaveis_categoricas],
        dtype=int
    )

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

    df_numerico = df_selecionado[
        variaveis_numericas
    ].copy()

    X = pd.concat(
        [df_numerico, df_categorico],
        axis=1
    )

    scaler = StandardScaler()

    X_padronizado = scaler.fit_transform(X)

    return X, y, scaler, X_padronizado


if __name__ == "__main__":
    df = carregar_dados()

    df_selecionado = preparar_dados(df)

    X, y, scaler, X_padronizado = preparar_dados_clusterizacao(
        df_selecionado
    )

    print("Base carregada:", df.shape)
    print("Dados selecionados:", df_selecionado.shape)
    print("Dados preparados:", X.shape)
    print("Dados padronizados:", X_padronizado.shape)
    print("Valores ausentes:", df_selecionado.isnull().sum().sum())
    print(
        "Arquivo salvo:",
        PASTA_PROCESSADOS / "dados_selecionados.csv"
    )