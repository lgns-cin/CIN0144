# Previsão de Churn(Praso)

Projeto da disciplina CIN0144 (Aprendizado de Máquina e Ciência de Dados): modelos de ML pra prever o engajamento de clientes da Praso a partir de dados cadastrais (leads) e de comportamento de compra.

**Autores:** Amanda Trinity, Luan Gustavo, Maria Eduarda Torres, Maria Luisa Brandão

## Estrutura

- `eda.ipynb`: análise exploratória dos dados.
- `pré-processamento.ipynb`: limpeza, encoding e engenharia de atributos.
- `modelagem.ipynb`: treino, tunagem de hiperparâmetros (Optuna) e avaliação dos modelos (regressão logística, SVM e MLP) pras duas frentes do problema.
- `lib/`: funções de pré-processamento reaproveitadas entre os notebooks (`leads.py`, `comportamental.py`).
- `data/`: datasets fornecidos pela Praso (não versionado).

# Setup
Recomendamos instalar o [uv](https://docs.astral.sh/uv/getting-started/installation/) pra gerenciar o ambiente virtual do Python e todas as dependências, mas se não quiserem, vocês podem fazer na mão com o [requirements.txt](./requirements.txt).

### Instalação de dependências:

* **Com uv**:
```sh
uv sync
```

* **Sem uv**:

1. Crie o ambiente virtual

```sh
python -m virtualenv venv .venv
```

2. Ative o ambiente virtual (varia de plataforma a plataforma)
    * `.\.venv\Scripts\activate` no Windows Powershell, exemplo

3. Instale as dependências

```sh
pip install -r requirements.txt
```
