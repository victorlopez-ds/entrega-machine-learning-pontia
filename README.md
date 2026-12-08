# Predicción de cancelación de reservas con machine learning

Autores: Daniel Monroy, Juan Daruich y Víctor López.

## Descripción del problema y de los datos

La tarea consiste en entrenar un modelo de clasificación binaria que, a partir de las características conocidas en el momento de la reserva, anticipe si esa reserva acabará cancelada (`is_canceled`).

Una cancelación supone coste operativo y habitaciones que dejan de venderse. Anticiparla permite overbooking controlado, políticas de depósito y seguimiento de las reservas con más riesgo. Por eso el problema encaja en una tarea de aprendizaje automático supervisado.

El dataset está en `data/raw/dataset_practica_final.csv`: **119.390 reservas** y **32 columnas**. La clase positiva (cancelada) es aproximadamente el **37 %** y la negativa el **63 %**. El reparto no es extremo, pero sí está desbalanceado, así que la partición es estratificada (`test_size=0.2`, `random_state=42`).

Las variables cubren la antelación (`lead_time`), el cliente, el precio medio diario (`adr`), el canal y el segmento, el calendario de llegada y las condiciones de la estancia (duración, tipo de cliente, solicitudes especiales, depósito). Hay nulos en `children` (4), `country` (488), `agent` (16.340) y `company` (112.593). Los dos últimos son identificadores con cardinalidad alta.

`reservation_status` y `reservation_status_date` se eliminan antes de entrenar: describen el estado final de la reserva y filtrarían la etiqueta al modelo.

## Análisis exploratorio

El análisis está en `notebooks/exploracion/eda_inicial.ipynb`. Partimos de hipótesis sobre antelación, historial del cliente, precio, depósito, canal, calendario y características de la estancia, y las contrastamos con la tasa de cancelación.

- **Antelación.** A más días entre la reserva y la llegada, mayor tasa de cancelación. El crecimiento es más rápido en los primeros 50 días y después se atenúa. No aparece un umbral a partir del cual la tasa se dispare.
- **Cliente.** Los huéspedes nuevos cancelan más de 20 puntos porcentuales por encima de los que ya se habían alojado. Quien acumula cancelaciones previas vuelve a cancelar con mucha más frecuencia. La mayoría de las reservas, aun así, corresponde a clientes sin cancelaciones anteriores.
- **Precio.** La distribución de `adr` es muy parecida en canceladas y no canceladas. El coste diario, por sí solo, discrimina poco.
- **Depósito.** El resultado es el contrario de la hipótesis inicial: las reservas *Non Refund* se cancelan casi en su totalidad. No son, en general, turistas que reservan por su cuenta, sino agencias y turoperadores (TA/TO) que bloquean cupos con mucha antelación, pagan un depósito no reembolsable y cancelan lo que no venden. Por eso se conserva `deposit_type`: separa muy bien las dos clases, pero hay que leerla junto con el canal y `lead_time`.
- **Canal.** TA/TO cancela bastante más que la reserva directa y también reserva con más antelación. La hipótesis de que lo online cancela más que el resto no se sostiene. Las reservas de empresa sí cancelan menos.
- **Calendario.** La tasa es bastante uniforme entre meses, también en temporada alta. Tampoco se aprecia una diferencia clara entre noches de fin de semana y noches entre semana.
- **Estancia.** Sin noches de hotel la cancelación es muy baja. Entre 1 y 14 noches se concentra en torno al 30-40 %. Por encima de dos semanas supera el 50 %, en línea con los bloqueos de TA/TO. Las reservas de más de una persona cancelan más que las individuales. A más solicitudes especiales, menor tasa de cancelación: el cliente está más comprometido con la estancia.

En resumen, las señales más útiles son la antelación, el historial de cancelaciones, el tipo de depósito leído en su contexto de agencia, el tamaño del grupo y las solicitudes especiales. El mes, el fin de semana y el precio diario aportan poco por separado.

## Diseño del sistema

Cada modelo se desarrolló primero en un notebook de `notebooks/finales/`, con la carga, la partición, el preprocesado, el entrenamiento y la evaluación escritos en el propio notebook. Árbol de decisión, XGBoost, random forest, regresión logística y perceptrón multicapa siguen ese procedimiento y no importan `src/`. KNN y SVM reutilizan ya las funciones de `src/`.

Esos bloques se extrajeron después a scripts para poder entrenar sin abrir un notebook y compartir el mismo preprocesado:

| Módulo | Función |
|---|---|
| `src/config.py` | Rutas, `random_state`, tamaño del test, lista de columnas y columnas a descartar |
| `src/data.py` | Carga del CSV y `train_test_split` estratificado |
| `src/preprocessing.py` | Imputación, one-hot con `min_frequency=10` y escalado |
| `src/evaluation.py` | Accuracy, precision, recall, F1 y matriz de confusión en `outputs/` |
| `src/train_*.py` | Entrenamiento y guardado de cada modelo en `models/` |

Los árboles no necesitan escalado. El preprocesado compartido de los scripts sí aplica `StandardScaler` a las numéricas, porque lo exigen la regresión logística y el MLP, y en los árboles el escalado monótono por columna no cambia los cortes. El one-hot agrupa las categorías raras (`min_frequency=10`) y trata los valores no vistos en test con `handle_unknown="ignore"`. Los nulos categóricos pasan a la categoría `Unknown`.

El MLP es una red densa 64-32 con ReLU, salida sigmoide, Adam y entropía binaria, entrenada con TensorFlow/Keras.

## Resultados y elección final

Métricas en el conjunto de test (20 %, estratificado), tomadas de los notebooks ya ejecutados:

| Modelo | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Regresión logística | 0.83 | 0.81 | 0.71 | 0.76 | 0.9135 |
| Árbol de decisión | 0.86 | 0.81 | 0.82 | 0.81 | — |
| XGBoost | 0.88 | 0.86 | 0.80 | 0.83 | — |
| Random forest | 0.89 | 0.89 | 0.81 | 0.85 | 0.9592 |

La regresión logística es el modelo más simple y el de peor recall: deja sin detectar una parte mayor de las cancelaciones. Random forest y XGBoost se mueven en un rango parecido, por encima del árbol individual. Random forest es el que mejor separa las dos clases entre los modelos con curva ROC guardada (AUC 0.959).

El perceptrón multicapa está implementado en `notebooks/finales/multilayer-perceptron.ipynb` y en `src/train_mlp.py`. KNN y SVM están en `notebooks/finales/model-knn.ipynb` y `model-svm.ipynb`.

Un modelo más complejo no justifica por sí solo la elección. Random forest y XGBoost rinden al nivel alto de esta comparación y permiten inspeccionar qué variables empujan la predicción, algo útil para el hotel. Nos quedaríamos con un modelo de conjunto de árboles, en concreto **random forest** por el equilibrio entre accuracy, F1 y AUC, con XGBoost como alternativa muy cercana.

## Reflexión crítica

Estos resultados son de un conjunto de test extraído del mismo histórico. En producción la distribución de canales, precios y antelación cambia, y es razonable esperar una caída de las métricas. No hemos hecho validación cruzada ni una búsqueda amplia de hiperparámetros en los modelos de la tabla, así que las cifras describen esta configuración, no el techo de cada algoritmo.

`deposit_type` discrimina mucho porque mezcla la política del hotel con el comportamiento de las agencias. Si en el futuro esa variable no llega en el mismo formato, o si el hotel cambia las condiciones de depósito, el modelo puede degradarse. Lo mismo ocurre si faltan columnas de las que el preprocesado depende: el pipeline actual espera el mismo esquema de entrada.

El histórico incluye identificadores de agencia y empresa con muchísimos nulos. Tratarlos como categorías ayuda a capturar el canal, pero también ata el modelo a códigos que pueden no repetirse.

Pasar esto a producción pediría, además del modelo, monitorización de la deriva, reentrenamiento, un contrato claro de las variables disponibles en el momento de reservar,etc.

## Roles

Víctor hizo el análisis exploratorio y los pipelines de árbol de decisión, XGBoost y perceptrón multicapa. Juan hizo la regresión logística y el random forest. Daniel hizo KNN y SVM.

## Cómo ejecutar el proyecto

Python **3.12.10**. Las librerías y sus versiones están fijadas en `requirements.txt` (y también en `pyproject.toml`). Hace falta TensorFlow para el MLP. En Windows se ejecuta en CPU.

Desde la raíz del repositorio, con [uv].

```powershell
uv sync
.\.venv\Scripts\Activate.ps1
```

Notebooks (kernel del entorno `.venv`):

- Exploración: `notebooks/exploracion/eda_inicial.ipynb`
- Modelos: `notebooks/finales/`

Cada script imprime las métricas, escribe la matriz de confusión en `outputs/` y guarda el modelo en `models/`.



## Estructura

```text
data/raw/                  dataset
notebooks/exploracion/     EDA
notebooks/finales/         modelos
src/                       funciones compartidas y scripts de entrenamiento
models/                    modelos entrenados
outputs/                   matrices de confusión y curvas ROC
requirements.txt           dependencias fijadas
pyproject.toml             misma definición del proyecto para uv
.gitignore                 excluye .venv, cachés y checkpoints
```
