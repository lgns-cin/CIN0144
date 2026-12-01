from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OrdinalEncoder, StandardScaler

from lib import leads

RANDOM_SEED= 42
TEST_RATIO= 0.2

TO_DROP = ['id_pedido', 'data_entrega']


def dataset() -> pd.DataFrame:
    leads_raw = pd.read_csv('data/churn_aplicacao_leads_final.csv')
    pedidos = pd.read_csv('data/churn_comportamental_pedidos_final.csv')

    total = leads_raw.merge(right=pedidos, on='id_cliente', how='left')
    comportamental_raw: pd.DataFrame = total[total.id_pedido.notna()]  # Clientes que tem pedidos

    comportamental_raw.data_entrega = comportamental_raw.data_entrega.apply(pd.to_datetime)
    datas = comportamental_raw.data_entrega

    intervalo_total = (datas.max() - datas.min()).days
    test_timeframe = pd.to_timedelta(intervalo_total * TEST_RATIO, 'days')

    ordered = comportamental_raw.sort_values(by='data_entrega')
    date_threshold = pd.to_datetime(ordered.data_entrega.max()) - test_timeframe

    comportamental_raw_train_val = ordered[ordered.data_entrega < date_threshold]
    comportamental_raw_test = ordered[ordered.data_entrega >= date_threshold]

    return pd.DataFrame({  # pondo tudo num DataFrame só pela facilidade de acesso
        'train_val': {
            'X': comportamental_raw_train_val,
            'y': comportamental_raw_train_val.pop('churned'),
        },
        'test': {
            'X': comportamental_raw_test,
            'y': comportamental_raw_test.pop('churned'),
        },
    })


def _tabela_churn(comportamental: pd.DataFrame) -> pd.Series:
    return (
        comportamental.train_val.X
        .assign(churned=comportamental.train_val.y)
        .drop_duplicates('id_cliente')
        .set_index('id_cliente')['churned']
    )


def _get_lower_bound(range: str) -> float:
    lower_bound = range.strip('()[]').split(',')[0]
    return float(lower_bound)


def _get_ordered_ranges(data: pd.Series):
    return sorted(data.dropna().unique(), key=_get_lower_bound)


def _get_mode_pipeline(values: list[str]) -> Pipeline:
    return Pipeline(steps=[
        # troque valores faltantes pelo valor mais frequente...
        ("impute_mode",    SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        # se não houver valores, use o menor valor dos intervalos...
        ("impute_no_mode", SimpleImputer(missing_values=0, strategy="constant", fill_value=values[0], keep_empty_features=True)),
        # encoding preservando a ordem
        ("encode_values",  OrdinalEncoder(categories=[values])),
    ])


def _extract_mode(X: pd.Series) -> int:
    modes: list[int] = sorted(X.mode())

    # Como é mais comum que os pedidos tenham valor/produtos menores,
    # pego o menor valor se o conjunto for multimodal
    # Se o cliente não tem valores, retornar o menor possível
    return min(modes, default=0)


def _extract_freq_pedidos(data_entrega: pd.Series) -> float:
    days = data_entrega.drop_duplicates().sort_values()

    if len(days) == 1:
        # se só tiver um pedido, a frequência é 0
        return 0.0

    return days.diff().dt.days.mean()


def _extract_variancia_freq(data_entrega: pd.Series, freq_pedidos: pd.Series) -> float:
    days = data_entrega.drop_duplicates().sort_values()

    if len(days) == 1:
        # se só tiver um pedido, não há intervalos para variar
        return 0.0

    intervalos = days.diff().dt.days.dropna()

    # variância populacional: média do quadrado do desvio de cada intervalo
    # em relação à frequência média (que já foi calculada)
    return ((intervalos - freq_pedidos.iloc[0]) ** 2).mean()  # .mean() remove o NaN


def _sort_by_date(X: pd.DataFrame):
    X.data_entrega = X.data_entrega.apply(pd.to_datetime)
    X = X.sort_values(by='data_entrega').reset_index(drop=True)

    return X


def _get_feature_names(valores: list[str], produtos: list[str], new_features: list[str]):
    def get_feature_names(_, original_features: np.ndarray):
        original_features: list[str] = original_features.tolist()

        for dropped in TO_DROP:
            original_features.remove(dropped)

        return original_features + new_features

    return get_feature_names


def preprocessor(timeframe_in_days: int) -> Pipeline:
    """
    Pipeline de pré-processamento comportamental: ordena por data e agrega os pedidos
    de cada cliente numa janela de tempo de `timeframe_in_days` dias.
    """

    comportamental = dataset()

    valores = _get_ordered_ranges(comportamental.train_val.X.valor)
    produtos = _get_ordered_ranges(comportamental.train_val.X.produtos)

    new_features = ['num_pedidos', 'freq_pedidos', 'variancia_freq', 'janela']

    def extract_features(X: pd.DataFrame, referencia: pd.Timestamp):
        X.valor = _get_mode_pipeline(valores).fit_transform(pd.DataFrame(X.valor))
        X.produtos = _get_mode_pipeline(produtos).fit_transform(pd.DataFrame(X.produtos))

        X.valor = _extract_mode(X.valor)
        X.produtos = _extract_mode(X.produtos)

        X['num_pedidos'] = X.data_entrega.count()
        X['freq_pedidos'] = _extract_freq_pedidos(X.data_entrega)
        X['variancia_freq'] = _extract_variancia_freq(X.data_entrega, X.freq_pedidos)

        X.drop(TO_DROP, axis='columns', inplace=True)
        X.drop_duplicates(inplace=True)

        return X

    def extract_by_id_cliente(X: pd.DataFrame, referencia: pd.Timestamp):
        return X.groupby('id_cliente', as_index=False)[X.columns]  \
                .apply(lambda grupo: extract_features(grupo, referencia))  \
                .sort_index(ignore_index=True)

    def aggregate_data(X: pd.DataFrame, timeframe_in_days: int):
        timedelta = pd.to_timedelta(timeframe_in_days, 'days')
        total_days: int = X.data_entrega.nunique()

        remainder = pd.to_timedelta(total_days % timeframe_in_days, 'days')
        print(f'Dividindo {total_days} dias em {total_days // timeframe_in_days} janelas de {timeframe_in_days} dias.')

        # desconsidere os primeiros dias se eles não caberem em uma janela
        current_day: pd.Timestamp = X.data_entrega.min() + remainder
        print(f'Sobrarão {remainder.days} dias, começando em {current_day.date()}...')

        groups = []
        while current_day < X.data_entrega.max():
            next_day = current_day + timedelta

            # a janela é o intervalo [CURRENT_DAY, NEXT_DAY)
            mask = (X.data_entrega >= current_day) & (X.data_entrega < next_day)
            grupo = extract_by_id_cliente(X[mask], referencia=next_day)  # recencia contada ate o fim da janela
            grupo['janela'] = len(groups)  # marca de qual janela essa linha veio
            groups.append(grupo)

            print(f'Janela {len(groups)}: [{current_day.date()} -> {next_day.date()}) ({groups[-1].shape[0]} amostras)')
            current_day = next_day

        return pd.concat(groups, ignore_index=True)

    sorter = FunctionTransformer(_sort_by_date, feature_names_out='one-to-one')
    feature_extractor = FunctionTransformer(
        aggregate_data,
        kw_args={'timeframe_in_days': timeframe_in_days},
        feature_names_out=_get_feature_names(valores, produtos, new_features),
    )

    return Pipeline(steps=[
        ('sort',             sorter),
        ('extract_features', feature_extractor),
    ])


def get_window_splits(janela: pd.Series):
    janelas_unicas = sorted(janela.unique())
    tscv = TimeSeriesSplit(n_splits=len(janelas_unicas) - 1)

    splits = []
    for i, (treino, teste) in enumerate(tscv.split(janelas_unicas)):
        idx_treino = janela.index[janela.isin(treino)].to_numpy()
        idx_teste = janela.index[janela.isin(teste)].to_numpy()

        print(f'fold {i}: treino=janelas {treino} ({len(idx_treino)} linhas), teste=janela {teste} ({len(idx_teste)} linhas)')
        splits.append((idx_treino, idx_teste))

    return splits


def get_dados_agregados(timeframe_in_days: int) -> tuple[pd.DataFrame, pd.Series, list]:
    comportamental = dataset()
    tabela_churn = _tabela_churn(comportamental)

    agregador = preprocessor(timeframe_in_days)
    X_agregado = agregador.fit_transform(comportamental.train_val.X)
    y_agregado = X_agregado['id_cliente'].map(tabela_churn)

    splits = get_window_splits(X_agregado['janela'])
    X_agregado = X_agregado.drop(columns='janela')

    return X_agregado, y_agregado, splits


@lru_cache(maxsize=None)
def get_dados_agregados_cache(timeframe_in_days: int):
    # a agregação leva de 1 a 2 minutos
    return get_dados_agregados(timeframe_in_days)


def pipeline(model) -> Pipeline:
    """
    Acrescenta um modelo ao final da pipeline de pré-processamento dos leads
    (reaproveitada aqui, já que os dados comportamentais também têm as colunas
    cadastrais) e adiciona uma etapa de feature scaling.
    """

    return Pipeline(steps=[
        ('preprocess_data', leads.preprocessor()),
        ('scale_features',  StandardScaler()),
        ('model',            model),
    ])


def aucroc_temporal(modelo, dias: int):
    X, y, splits = get_dados_agregados_cache(dias)
    results = cross_validate(modelo, X, y, cv=splits, scoring='roc_auc')
    return results['test_score'].mean()


def _notas(m, X):
    # MLPClassifier não tem decision_function, só predict_proba
    if hasattr(m, 'decision_function'):
        return m.decision_function(X)
    return m.predict_proba(X)[:, 1]


def diagnostico_overfitting(modelo, dias: int):
    X, y, splits = get_dados_agregados(dias)

    treinos, validacoes = [], []
    for treino, val in splits:
        m = clone(modelo).fit(X.loc[treino].copy(), y.loc[treino])
        notas_treino = _notas(m, X.loc[treino].copy())
        notas_val = _notas(m, X.loc[val].copy())
        treinos.append(roc_auc_score(y.loc[treino], notas_treino))
        validacoes.append(roc_auc_score(y.loc[val], notas_val))

    return {
        'janela (dias)': dias,
        'AUCROC treino': np.mean(treinos),
        'AUCROC validação': np.mean(validacoes),
    }


def test_hyperparam(model, hyperparameter: str, test_values: list, X, y, splits, **fixed_params):
    """
    Mesma função de `test_hyperparam_leads`, mas recebendo `X`, `y` e `splits` explicitamente
    (os dados comportamentais dependem da janela de tempo escolhida, então não tem um
    conjunto fixo pra usar como padrão igual o de leads).
    """

    result_dict = {}

    for val in test_values:
        params = fixed_params | {hyperparameter: val}
        model_pipeline = pipeline(model(**params))

        results = cross_validate(
            model_pipeline,
            X, y,
            cv=splits,
            return_estimator=True,
            return_indices=True,
            scoring='roc_auc',
        )

        result_dict |= {val: results['test_score'].mean()}

    print('resultados:')

    best = (None, 0)
    for v, result in result_dict.items():
        best = (v, result) if result > best[1] else best
        print(f'{hyperparameter} = {v!s:6s} :: {result:.5f}')

    print('\nmelhor resultado:')
    print(f'{hyperparameter} = {best[0]!s:6s} :: {best[1]:.5f}')
