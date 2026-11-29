"""
Todo o código escrito para tratar do pré-processamento dos leads para o projeto.

Esse código é copiado diretamente do notebook. SE MUDAREM ALGUMA PARTE LÁ, MUDEM AQUI!
"""

import re

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)

RANDOM_SEED     = 42
TRAIN_VAL_RATIO = 0.8
TEST_RATIO      = 0.2

def dataset() -> pd.DataFrame:
    leads_raw = pd.read_csv('data/churn_aplicacao_leads_final.csv')
    leads_raw_X, leads_raw_y = leads_raw, leads_raw.pop('churned')

    leads_raw_train_val_X, leads_raw_test_X, leads_raw_train_val_y, leads_raw_test_y = train_test_split(
        leads_raw_X,
        leads_raw_y,
        train_size=TRAIN_VAL_RATIO,
        test_size=TEST_RATIO,
        random_state=RANDOM_SEED,
        stratify=leads_raw_y
    )

    return pd.DataFrame({
        'train_val': {
            'X': leads_raw_train_val_X,
            'y': leads_raw_train_val_y,
        },
        'test': {
            'X': leads_raw_test_X,
            'y': leads_raw_test_y,
        },
    })

def preprocessor():
    TO_DROP = ['id_cliente', 'uf', 'google_maps_avaliacao', 'google_maps_contagem_avaliacoes','cnae_codigo']
    
    def extract_tem_ifood(X: pd.DataFrame):
        X['tem_ifood'] = (X.ifood_faixa_preco.notna() | X.ifood_contagem_avaliacoes.notna()).astype(int)
        X.drop(columns=['ifood_contagem_avaliacoes', 'ifood_faixa_preco'], inplace=True)
        
        return X

    IFOOD_FEATURE_EXTRACTOR = FunctionTransformer(extract_tem_ifood, feature_names_out=lambda _, __: ['tem_ifood'])

    # sabemos que google_maps_tem_website ou é 1 ou é nan,
    # então só basta imputar onde tem nan => 0
    GOOGLE_MAPS_IMPUTER = SimpleImputer(missing_values=np.nan, strategy='constant', fill_value=0)

    def get_lower_bound(range: str) -> float:
        lower_bound = range.strip('()[]').split(',')[0]
        return float(lower_bound)

    def get_ordered_ranges(data: pd.Series):
        return sorted(data.dropna().unique(), key=get_lower_bound)

    CAPITAIS_SOCIAIS = get_ordered_ranges(dataset().train_val.X.capital_social)
    IDADES_CNPJ = get_ordered_ranges(dataset().train_val.X.idade_cnpj)

    CAPITAL_SOCIAL_ENCODER = OrdinalEncoder(categories=[CAPITAIS_SOCIAIS])
    IDADE_CNPJ_ENCODER = OrdinalEncoder(categories=[IDADES_CNPJ])

    # vamos usar a função do numpy correspondente a f(x) = ln(1+x)
    # pois os valores de x podem ser 0 e queremos valores reais
    LOG_TRANSFORMER = FunctionTransformer(np.log1p, feature_names_out='one-to-one')

    def transform_natureza_juridica(X: pd.DataFrame):
        X.natureza_juridica = X.natureza_juridica.str[:5].isin(['206-2', '224-0']).astype(int)
        return X

    NATUREZA_JURIDICA_TRANSFORMER = FunctionTransformer(transform_natureza_juridica, feature_names_out='one-to-one')

    def extract_qtd_credores(X: pd.DataFrame):
        X.serasa_credores = X.serasa_credores.apply(lambda str: len(re.split(r',\s', str)) if pd.notna(str) else 0)
        return X

    QTD_CREDORES_EXTRACTOR = FunctionTransformer(extract_qtd_credores, feature_names_out='one-to-one')

    FONTES_CLIENTE = [f'Fonte {n}' for n in range(1, 6)]
    FONTE_CLIENTE_ENCODER = OneHotEncoder(categories=[FONTES_CLIENTE], feature_name_combiner=lambda feature, val: f'{feature}_{val[-1]}')

    # segmentos com pelo menos 30 leads,com base na EDA --> 14 dos 21
    SEGMENTOS = [f'Segmento {n}' for n in [2, 3, 4, 5, 8, 10, 11, 13, 14, 15, 16, 18, 19, 20]]
    SEGMENTO_ENCODER = OneHotEncoder(categories=[SEGMENTOS],handle_unknown='ignore',feature_name_combiner=lambda feature, val: f'{feature}_{val.split()[-1]}')

    RMF= ['CAUCAIA', 'MARACANAU', 'MARANGUAPE', 'PACATUBA', 'ITAITINGA', 'EUSEBIO', 'AQUIRAZ', 'GUAIUBA', 'HORIZONTE','PACAJUS', 'CHOROZINHO', 'SAO GONCALO DO AMARANTE', 'PINDORETAMA', 'CASCAVEL', 'PARACURU', 'PARAIPABA','TRAIRI', 'SAO LUIS DO CURU']

    def transform_municipio(X: pd.DataFrame):
        X['municipio'] = np.select(
            [X['municipio'] == 'FORTALEZA', X['municipio'].isin(RMF)],
            ['Fortaleza', 'RMF'],
            'Interior',
        )
        return X

    # pipeline já que são dois passos em sequência
    REGIAO_PIPELINE = Pipeline([
        ('regiao', FunctionTransformer(transform_municipio, feature_names_out='one-to-one')),
        ('onehot', OneHotEncoder(categories=[['Fortaleza', 'RMF', 'Interior']],feature_name_combiner=lambda feature, val: f'regiao_{val}')),
    ])

    return ColumnTransformer(
        transformers=[
            # nome da etapa                    transformador usado            # colunas afetadas
            ('drop',                           'drop',                        TO_DROP),
            ('extract_tem_ifood',              IFOOD_FEATURE_EXTRACTOR,       ['ifood_contagem_avaliacoes', 'ifood_faixa_preco']),
            ('impute_google_maps_tem_website', GOOGLE_MAPS_IMPUTER,           ['google_maps_tem_website']),
            ('encode_capital_social',          CAPITAL_SOCIAL_ENCODER,        ['capital_social']),
            ('encode_idade_cnpj',              IDADE_CNPJ_ENCODER,            ['idade_cnpj']),
            ('transform_contagens_serasa',     LOG_TRANSFORMER,               ['serasa_contagem_negativacoes', 'serasa_contagem_protestos']),
            ('transform_natureza_juridica',    NATUREZA_JURIDICA_TRANSFORMER, ['natureza_juridica']),
            ('extract_qtd_credores',           QTD_CREDORES_EXTRACTOR,        ['serasa_credores']),
            ('encode_segmento_cliente',        SEGMENTO_ENCODER,              ['segmento_cliente']),
            ('encode_fonte_cliente',           FONTE_CLIENTE_ENCODER,         ['fonte_cliente']),
            ('encode_regiao',                  REGIAO_PIPELINE,               ['municipio']),
        ],
        remainder='passthrough',
        verbose_feature_names_out=False,
    )

def pipeline(model) -> Pipeline:
    """
    Acrescenta um modelo ao final da pipeline de transformação dos dados dos leads e
    adiciona uma etapa de feature scaling após o pré-processamento inicial dos dados.
    """

    return Pipeline(steps=[
        ('preprocess_data', preprocessor()),
        ('scale_features',  StandardScaler()),
        ('model',           model),
    ])