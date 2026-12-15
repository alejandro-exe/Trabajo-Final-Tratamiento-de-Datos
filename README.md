# Clasificación temática de proyectos H2020 en la taxonomía EuroSciVoc

Andrea Medrano Romera · Daniel Fernández Alonso · Jesús Lapastora Núñez · Alejandro Tolosa Cabrero

Proyecto final de Procesamiento de Datos (Máster en Ingeniería de Telecomunicación). El objetivo es predecir, a partir del resumen de un proyecto H2020 (CORDIS), su disciplina científica en la taxonomía EuroSciVoc. La tarea principal es el nivel 2 (39 clases); el nivel 1 (6 clases) sirve como comparación. Se comparan tres representaciones del texto (TF-IDF, Word2Vec y embeddings de MiniLM) con un clasificador lineal, redes neuronales en PyTorch y el ajuste fino de un Transformer. La evaluación usa macro-F1 sobre un conjunto de test que no interviene en ninguna decisión, con bootstrap pareado y un análisis de los errores sobre la propia taxonomía.

| Carpeta | Contenido | Responsable |
|---|---|---|
| [`1_datos_y_eda`](1_datos_y_eda) | Carga de datos, etiquetas, partición, análisis exploratorio y baseline | Andrea |
| [`2_representaciones_y_clasificacion`](2_representaciones_y_clasificacion) | TF-IDF, Word2Vec, embeddings contextuales, LinearSVC, comparación de encoders y clustering | Dani |
| [`3_redes_neuronales`](3_redes_neuronales) | MLP en PyTorch (rutas A y B) y fine-tuning del Transformer (ruta C) | Jesús |
| [`4_evaluacion_comparativa`](4_evaluacion_comparativa) | Comparación de modelos, incertidumbre, errores y análisis del clustering | Alejandro |

Los datos preparados, las matrices de las representaciones y los modelos lineales pesan demasiado para el repositorio y están en las [releases](https://github.com/alejandro-exe/Trabajo-Final-Tratamiento-de-Datos/releases): [`resultados_parte1`](https://github.com/alejandro-exe/Trabajo-Final-Tratamiento-de-Datos/releases/tag/resultados_parte1) y [`resultados_parte2`](https://github.com/alejandro-exe/Trabajo-Final-Tratamiento-de-Datos/releases/tag/resultados_parte2). En [§8](#8-reproducción) se explica qué contiene cada una y dónde se descomprime.

## Índice

1. [Datos y etiquetas](#1-datos-y-etiquetas)
2. [Representaciones y clasificador lineal](#2-representaciones-y-clasificador-lineal)
3. [Redes neuronales](#3-redes-neuronales)
4. [Evaluación](#4-evaluación)
5. [Extensiones](#5-extensiones)
6. [Conclusiones](#6-conclusiones)
7. [Limitaciones](#7-limitaciones)
8. [Reproducción](#8-reproducción)
9. [Autoría y créditos](#9-autoría-y-créditos)

## 1. Datos y etiquetas

### 1.1 Etiquetado

El fichero de proyectos tiene 35 378 filas y 19 variables (13 de texto, 2 enteras, 2 decimales y 2 fechas), sin filas ni identificadores duplicados. Cada proyecto trae uno o varios códigos EuroSciVoc. Para construir la etiqueta se recorren sus códigos en el orden original y se toma la primera categoría que tiene ancestro de nivel 2; su raíz da la etiqueta de nivel 1. La entrada de los modelos es únicamente el resumen: no se usan `topic` ni otras columnas que puedan revelar la etiqueta.

| Paso | Proyectos | % |
|---|---:|---:|
| Proyectos de partida | 35 378 | 100 |
| Sin ningún código EuroSciVoc | −3 326 | 9,40 |
| Con códigos, pero ninguno de nivel 2 | −70 | 0,20 |
| **Proyectos etiquetados** | **31 982** | **90,40** |
| Referencia: mirando solo el primer código | 31 951 | 90,31 |

La cifra orientativa del enunciado (90,31 %) corresponde a mirar solo el primer código. La diferencia son 31 proyectos cuyo primer código es demasiado general, pero que tienen otro posterior válido; se aplica la regla tal como está escrita.

Valores ausentes (el resto de variables está completo):

| Variable | Ausentes | % |
|---|---:|---:|
| `patentID` | 34 499 | 97,52 |
| `masterCall` | 20 358 | 57,54 |
| `publicationID` | 18 166 | 51,35 |
| `euroSciVocCode` | 3 326 | 9,40 |
| `startDate`, `endDate` | 11 | 0,03 |
| `summary` | 1 | < 0,01 |

El **67,8 %** de los proyectos tiene más de una categoría de nivel 2 válida, aunque solo se usa la primera. Es coherente con el «~68 %» del enunciado y es clave para interpretar los errores (§4.7).

### 1.2 Partición y baseline

La partición es única para todo el trabajo: 70/15/15, estratificada por la etiqueta de nivel 2 y con semilla 42. Todas las partes usan exactamente los mismos proyectos.

| Partición | Proyectos |
|---|---:|
| train | 22 387 |
| validation | 4 797 |
| test | 4 798 |

El baseline predice siempre la clase mayoritaria de train (*biological sciences*):

| Nivel | Accuracy test | Macro-F1 test |
|---|---:|---:|
| 2 | 0,108 | 0,005 |
| 1 | 0,392 | 0,094 |

### 1.3 Análisis exploratorio

Las clases están muy desbalanceadas. En nivel 2, la mayor (*biological sciences*) tiene 3 464 proyectos (10,8 %) y la menor (*other medical sciences*), 9: una razón de 384,9. Seis clases tienen 9 proyectos o menos en test. En nivel 1 dominan *natural sciences* (12 523) y *engineering and technology* (6 625), mientras que *agricultural sciences* tiene solo 647.

Los resúmenes tienen 265 palabras de media y una mediana de 276 (rango 1–587). Los proyectos empiezan entre 2014 y 2023, con unos 4 500 por año entre 2015 y 2019. Los países coordinadores más frecuentes son Reino Unido (5 027), España (3 928), Alemania (3 464), Francia (3 035) e Italia (2 821).

| | |
|---|---|
| ![Clases de nivel 2](1_datos_y_eda/figuras/clases_nivel2.png) | ![Clases de nivel 1](1_datos_y_eda/figuras/clases_nivel1.png) |
| ![Longitud de los resúmenes](1_datos_y_eda/figuras/longitud_resumenes.png) | ![Proyectos por año](1_datos_y_eda/figuras/proyectos_por_anio.png) |
| ![Países coordinadores](1_datos_y_eda/figuras/paises.png) | ![Términos frecuentes](1_datos_y_eda/figuras/terminos_frecuentes.png) |

![Nube de palabras](1_datos_y_eda/figuras/nube_palabras.png)

Los términos más frecuentes (*project*, *new*, *research*, *based*, *data*) son vocabulario común de las propuestas y apenas distinguen disciplinas. Para ver qué contiene cada clase se eligió en train el proyecto más parecido a la media TF-IDF de su clase. Algunos ejemplos (la lista de las 39 clases está en `ejemplos_por_clase.csv`, en la release `resultados_parte1`):

| Clase de nivel 2 | Proyecto | Título |
|---|---|---|
| biological sciences | 724824 | *Algorithms and experimental tools for integrating very large-scale single cell genomics data* |
| computer and information sciences | 855978 | *KIProtect: The security layer for data science and artificial intelligence* |
| environmental engineering | 808585 | *A smart energy management system for energy transfers and improved grid efficiency* |
| clinical medicine | 660060 | *Bioinformatic approaches to identify and detect both disease- and drug-related genomic alterations in breast cancer patients* |
| sociology | 891932 | *Gender, Migration and Illiteracy. Policy and Practice for Social Integration* |
| mathematics | 833802 | *Resonances and Zeta Functions in Smooth Ergodic Theory and Geometry* |
| other medical sciences | 723718 | *A regional history of medicine in the modern Middle East, 1830-1960* |

El último ejemplo, de la clase más pequeña, también tiene asignada *history and archaeology*, pero la regla toma la primera categoría: ya se ve aquí el coste de la etiqueta única.

## 2. Representaciones y clasificador lineal

Todo lo que se aprende del corpus (vocabulario, IDF, Word2Vec y escaladores) se ajusta solo con train. Validation sirve para elegir el hiperparámetro C y test se predice una sola vez con el C elegido.

| Representación | Decisiones principales |
|---|---|
| TF-IDF | Minúsculas, palabras alfabéticas de 3 o más letras, sin stopwords inglesas y con stemming Snowball. Unigramas y bigramas, `min_df=5`, `max_df=0.8`, frecuencia sublineal y normalización L2. 119 739 términos en matrices dispersas |
| Word2Vec | Mismo preprocesado que TF-IDF. Skip-gram entrenado solo con train (100 dimensiones, ventana 5, `min_count=5`, 5 épocas). Cada documento es la media de sus palabras conocidas, después estandarizada con `StandardScaler`. Vocabulario de 18 892 términos; las palabras fuera de vocabulario se omiten (3,0 % de los tokens en validation y en test) |
| MiniLM congelado | [`all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) sobre el texto original, con pesos congelados. Media de la última capa sin *padding* (384 dimensiones). Hasta 512 tokens; lo que sobra se corta por el final: solo 28 de 31 982 resúmenes se truncan |
| BERT-Tiny congelado (extensión) | [`bert_uncased_L-2_H-128_A-2`](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2) (2 capas y 128 dimensiones), con el mismo procedimiento |

Dos comprobaciones sobre estas decisiones:

- **`max_df=0.8` no llega a eliminar ningún término.** La raíz más frecuente, *develop*, aparece en el 69 % de los resúmenes de train, y *project*, en el 64 %. Las expresiones repetitivas del corpus las atenúa el IDF, no la poda.
- **Solo un resumen de 31 982 queda sin ningún token utilizable.** Está en train y su texto es únicamente «H2020»; en Word2Vec recibe el vector cero antes de estandarizar.

Sobre cada representación se entrena un LinearSVC con `class_weight="balanced"`, eligiendo C ∈ {0,1; 1; 10} con el macro-F1 de validation (en caso de empate, el menor C).

| Macro-F1 de validation | C = 0,1 | C = 1 | C = 10 |
|---|---:|---:|---:|
| TF-IDF | 0,3983 | **0,4120** | 0,3702 |
| MiniLM congelado | **0,3253** | 0,3241 | 0,3093 |
| Word2Vec | **0,2761** | 0,2737 | 0,2740 |
| BERT-Tiny congelado (extensión) | 0,2226 | **0,2236** | 0,2221 |

Solo TF-IDF es sensible a C. En las representaciones densas la curva es casi plana y en dos de ellas el mejor valor es el menor de la rejilla, así que no se descarta que un C más pequeño mejorase algo.

Con el C elegido:

| Representación | C | Macro-F1 validation | Accuracy validation | Macro-F1 test | Accuracy test |
|---|---:|---:|---:|---:|---:|
| TF-IDF | 1 | **0,4120** | **0,5295** | **0,4062** | **0,5465** |
| MiniLM congelado | 0,1 | 0,3253 | 0,4173 | 0,3214 | 0,4275 |
| Word2Vec | 0,1 | 0,2761 | 0,3700 | 0,2776 | 0,3854 |
| BERT-Tiny congelado (extensión) | 1 | 0,2236 | 0,3077 | 0,2349 | 0,3239 |

| | |
|---|---|
| ![Macro-F1 por representación](2_representaciones_y_clasificacion/figuras/comparacion_representaciones.png) | ![Accuracy por representación](2_representaciones_y_clasificacion/figuras/comparacion_accuracy.png) |

<img src="2_representaciones_y_clasificacion/figuras/curvas_validacion_svm.png" alt="Curvas de validación de C" width="640">

TF-IDF gana con claridad, y validation y test casi coinciden. En resúmenes técnicos, los términos de dominio muy específicos discriminan mucho y un modelo lineal los aprovecha bien. Word2Vec pierde el orden al promediar y se entrenó con un corpus pequeño; MiniLM aporta contexto, pero sus pesos no están adaptados a la tarea. MiniLM admite 512 posiciones, aunque su configuración habitual en SentenceTransformers limita a 256; aquí se usaron 512. En CPU, extraer TF-IDF tardó 105 s y extraer MiniLM, 14 695 s.

## 3. Redes neuronales

Las tres rutas siguen las mismas reglas: selección solo por macro-F1 de validation, se guarda el mejor checkpoint por época (no la última) y test se evalúa una única vez con el modelo ya fijado. Nivel 1 y nivel 2 son experimentos independientes. La pérdida es `CrossEntropyLoss` y los entrenamientos se hicieron en una GPU NVIDIA RTX 5070 de 12 GB.

### 3.1 Ruta A · MLP sobre Word2Vec

Tras tres runs manuales se evaluó una muestra reproducible de 20 configuraciones de un espacio de 30 720: 5 arquitecturas (64, 128, 256, 128-64 y 256-128), 4 activaciones, 4 valores de dropout, con o sin ponderación de clases, 4 optimizadores, 4 tasas de aprendizaje, 4 valores de weight decay y 3 tamaños de batch. Las tres finalistas se repitieron con cinco semillas (7, 17, 73, 101 y 137):

| Finalista | Macro-F1 validation (media ± desviación) |
|---|---:|
| 1 (elegida, sin ponderación de clases) | 0,2936 ± 0,0033 |
| 2 (`class_weight="balanced"`) | 0,2933 ± 0,0019 |
| 3 (`class_weight="balanced"`) | 0,2931 ± 0,0031 |

Las diferencias entre finalistas son menores que la variación entre semillas, así que se eligió la de mejor media y accuracy: 100 → 128 → 39, LeakyReLU, dropout 0,3, Adam con lr 1e-3 y batch 256. El modelo final es el de la semilla 42. El nivel 1 usa la misma configuración.

| Nivel | Época | Macro-F1 validation | Macro-F1 test | Accuracy test |
|---|---:|---:|---:|---:|
| 2 | 27 | 0,296 | 0,306 | 0,482 |
| 1 | 29 | 0,606 | 0,592 | 0,666 |

### 3.2 Ruta B · MLP sobre MiniLM congelado

En exploraciones previas se fijaron AdamW (lr 1e-3, weight decay 1e-2), activación sigmoide, dropout 0,1, sin ponderación y batch 512; con lr 1e-4 el macro-F1 caía a ~0,10. La búsqueda final varió solo el tamaño de la red (5 configuraciones × 5 semillas):

| Capas ocultas | Macro-F1 validation (media ± desviación) |
|---|---:|
| **256** | **0,2857 ± 0,0018** |
| 128 | 0,2621 ± 0,0027 |
| 256-128 | 0,2399 ± 0,0009 |
| 64 | 0,2361 ± 0,0052 |
| 128-64 | 0,2068 ± 0,0050 |

Ganó una capa oculta de 256; añadir una segunda capa empeora. El modelo final es el de la semilla 73, la mejor de las cinco.

| Nivel | Época | Macro-F1 validation | Macro-F1 test | Accuracy test |
|---|---:|---:|---:|---:|
| 2 | 30 | 0,288 | 0,296 | 0,483 |
| 1 | 26 | 0,606 | 0,588 | 0,652 |

El batch de 512 se fijó en las exploraciones previas, pero con la semilla 42 un batch más pequeño da más macro-F1 y menos loss en validation:

| Batch | Máximo macro-F1 de validation | Mínima loss de validation |
|---:|---:|---:|
| 128 | **0,322** | **1,710** |
| 256 | 0,310 | 1,719 |
| 512 | 0,286 | 1,740 |

Con batch 512, la mejor época es la 29 o la 30 en las cinco semillas: la red parece no haber terminado de converger. Con 128, la MLP casi habría alcanzado a LinearSVC con MiniLM (0,325). No se cambió después de ver test y se recoge como limitación.

![Búsquedas de la ruta C y efecto del batch en la ruta B](4_evaluacion_comparativa/resultados/figuras/curvas_busquedas_c_y_batch_b.png)

### 3.3 Ruta C · fine-tuning de MiniLM

Se ajusta `all-MiniLM-L6-v2` como clasificador con Hugging Face, sobre el texto original (hasta 512 tokens), con AdamW y precisión BF16. Para explorar tasa de aprendizaje, batch, épocas y weight decay con pocos runs se usaron tres diseños Taguchi L9: en el primero, épocas y weight decay quedaron confundidos, así que el segundo fijó 10 épocas; el tercero usó batch 32 con acumulación y terminó 7 de sus 9 runs. Entre los 25 runs completos, solo con validation, ganó lr 5e-5, batch 8, weight decay 0,1 y 10 épocas, con la mejor época en la 8. El nivel 1 usa la misma configuración, sin búsqueda propia.

Segundo diseño L9 (10 épocas, una semilla; el batch efectivo es 8 por los pasos de acumulación):

| lr | Batch efectivo | Weight decay | Mejor época | Macro-F1 validation |
|---|---:|---:|---:|---:|
| 1e-5 | 8 | 0 | 10 | 0,348 |
| 1e-5 | 16 | 0,01 | 10 | 0,295 |
| 1e-5 | 32 | 0,1 | 10 | 0,277 |
| 2e-5 | 8 | 0,01 | 10 | 0,407 |
| 2e-5 | 16 | 0,1 | 9 | 0,352 |
| 2e-5 | 32 | 0 | 10 | 0,322 |
| **5e-5** | **8** | **0,1** | **8** | **0,424** |
| 5e-5 | 16 | 0 | 9 | 0,422 |
| 5e-5 | 32 | 0,01 | 10 | 0,401 |

En esta tabla, una tasa de aprendizaje mayor y un batch menor siempre mejoran el resultado (el weight decay cambia a la vez, así que su efecto no se puede separar). La ganadora está en los dos extremos de la rejilla, por lo que el óptimo podría quedar fuera de ella. La segunda mejor queda a 0,001: con una sola semilla no se distinguen.

Resultado de la configuración elegida:

| Nivel | Época | Macro-F1 validation | Macro-F1 test | Accuracy test |
|---|---:|---:|---:|---:|
| 2 | 8 | 0,424 | 0,391 | 0,550 |
| 1 | 3 | 0,665 | 0,666 | 0,716 |

En la mejor época de nivel 2, el macro-F1 de train es 0,784 frente a 0,424 en validation.

### 3.4 Curvas de aprendizaje

![Curvas de aprendizaje](4_evaluacion_comparativa/resultados/figuras/curvas_aprendizaje_finales.png)

En las rutas A y B, train y validation avanzan juntas y el macro-F1 de validation sigue subiendo despacio al final: no hay sobreajuste, y el límite lo pone la representación (y, en B, el batch). En la ruta C de nivel 2, la loss de validation toca su mínimo en la época 4 y después sube, mientras su macro-F1 sigue mejorando hasta la 8: el modelo se vuelve más confiado, y más equivocado cuando falla, pero ordena mejor las clases. Como la métrica del proyecto es macro-F1, se selecciona por ella y no por la loss. En nivel 1 ocurre antes: la loss es mínima en la época 2 y el macro-F1, máximo en la 3.

Las curvas de nivel 2 de las rutas A y B se recuperaron reentrenando la misma configuración y semilla; sus métricas finales coinciden con las del checkpoint (diferencia < 1e-8). El resto son los historiales originales.

## 4. Evaluación

### 4.1 Protocolo

Todos los modelos se comparan sobre los mismos 4 798 proyectos de test, a partir de predicciones de modelos ya fijados. Antes de aceptar las predicciones se comprueba que cubren exactamente la partición, que la etiqueta real coincide con la de referencia y que no hay clases fuera del mapa. Las métricas recalculadas coinciden con las de cada parte. Las predicciones de las rutas A y B se regeneraron desde sus checkpoints finales, sin reentrenar, y son idénticas a las exportadas originalmente; las de la ruta C se obtuvieron de la misma forma y reproducen sus métricas de validation.

Los modelos lineales de nivel 1 repiten el protocolo de nivel 2 cambiando solo la etiqueta (para TF-IDF se eligió C = 0,1).

La métrica principal es **macro-F1**: con 39 clases muy desbalanceadas, la accuracy y el F1 ponderado los dominan las clases grandes, y un modelo podría ignorar las pequeñas sin que se note. La incertidumbre se mide con un **bootstrap pareado**: 2 000 réplicas de test con semilla 42, las mismas para todos los modelos, de modo que cada diferencia se mide sobre los mismos proyectos. Los intervalos son de percentiles al 95 % y las comparaciones se corrigen por **Holm** (21 pares por nivel). Una diferencia se considera real solo si resiste la corrección. El intervalo no recoge la variabilidad por semilla de entrenamiento (≈ 0,002–0,003 en la ruta A) ni el optimismo de la selección.

### 4.2 Resultados globales

| Modelo | Macro-F1 N2 [IC 95 %] | Accuracy N2 | Macro-F1 N1 [IC 95 %] | Accuracy N1 |
|---|---|---:|---|---:|
| LinearSVC · TF-IDF | **0,406** [0,378–0,436] | 0,546 | 0,633 [0,614–0,650] | 0,675 |
| Fine-tuning · MiniLM (ruta C) | 0,391 [0,367–0,418] | **0,550** | **0,666** [0,647–0,684] | **0,716** |
| LinearSVC · MiniLM congelado | 0,321 [0,306–0,335] | 0,427 | 0,584 [0,567–0,602] | 0,632 |
| MLP · Word2Vec (ruta A) | 0,306 [0,289–0,326] | 0,482 | 0,592 [0,570–0,612] | 0,666 |
| MLP · MiniLM congelado (ruta B) | 0,296 [0,281–0,316] | 0,483 | 0,588 [0,566–0,608] | 0,652 |
| LinearSVC · Word2Vec | 0,278 [0,264–0,289] | 0,385 | 0,582 [0,564–0,598] | 0,625 |
| LinearSVC · BERT-Tiny congelado (extensión) | 0,235 [0,222–0,246] | 0,324 | 0,552 [0,535–0,568] | 0,597 |
| Baseline mayoritaria | 0,005 | 0,108 | 0,094 | 0,392 |

Combinaciones evaluadas (macro-F1 de test en nivel 2 y, entre paréntesis, en nivel 1; «—»: no evaluada):

| Representación | LinearSVC | MLP | Fine-tuning |
|---|---|---|---|
| TF-IDF | 0,406 (0,633) | — | — |
| Word2Vec | 0,278 (0,582) | 0,306 (0,592) | — |
| MiniLM congelado | 0,321 (0,584) | 0,296 (0,588) | — |
| MiniLM ajustado | — | — | 0,391 (0,666) |
| BERT-Tiny congelado (extensión) | 0,235 (0,552) | — | — |

![Macro-F1 por nivel](4_evaluacion_comparativa/resultados/figuras/macro_f1_niveles.png)

![Intervalos bootstrap](4_evaluacion_comparativa/resultados/figuras/bootstrap_ic_macro_f1.png)

### 4.3 Mejor configuración y diferencias reales

Por validation, la mejor configuración es la ruta C (0,4235), por delante de TF-IDF + LinearSVC (0,4120). Esa cifra es optimista: es el máximo de 25 runs con una sola semilla, y en test baja a 0,391. LinearSVC eligió entre solo 3 valores de C y pasa de 0,412 a 0,406.

La semianchura de los intervalos pareados indica qué diferencia se separa del ruido:

| Nivel | Semianchura del IC 95 % pareado | Mediana |
|---|---|---:|
| 2 | 0,013–0,028 | 0,026 |
| 1 | 0,012–0,023 | 0,018 |

Con 4 798 proyectos de test, una diferencia de macro-F1 menor de unas tres centésimas entre modelos de calidad parecida no es interpretable (unas dos en nivel 1).

| Comparación (nivel 2) | Diferencia | IC 95 % | p (Holm) | ¿Real? |
|---|---:|---|---:|---|
| TF-IDF − ruta C | +0,015 | [−0,010; 0,041] | 0,62 | No distinguibles |
| Ruta C − LinearSVC · MiniLM congelado | +0,070 | [0,045; 0,101] | < 0,001 | Sí |
| Ruta C − MLP · MiniLM congelado | +0,096 | [0,067; 0,120] | < 0,001 | Sí |
| TF-IDF − LinearSVC · MiniLM congelado | +0,085 | [0,060; 0,113] | < 0,001 | Sí |
| LinearSVC · MiniLM − LinearSVC · Word2Vec | +0,044 | [0,030; 0,057] | < 0,001 | Sí |
| MLP · Word2Vec − LinearSVC · Word2Vec | +0,028 | [0,013; 0,050] | 0,006 | Sí |
| LinearSVC · MiniLM − MLP · MiniLM | +0,026 | [0,003; 0,041] | 0,080 | No tras Holm |
| MLP · MiniLM − LinearSVC · Word2Vec | +0,018 | [0,003; 0,041] | 0,080 | No tras Holm |
| LinearSVC · MiniLM − MLP · Word2Vec | +0,016 | [−0,009; 0,032] | 0,62 | No |
| MLP · Word2Vec − MLP · MiniLM | +0,010 | [−0,008; 0,029] | 0,62 | No |

TF-IDF + LinearSVC y la ruta C no se distinguen con este test. Eso no demuestra que sean equivalentes: el intervalo admite desde una ventaja de 1 punto para la ruta C hasta una de 4 para TF-IDF. En accuracy (0,550 frente a 0,546) tampoco hay diferencia apreciable. El fine-tuning sí supera al mismo encoder congelado (+0,070 y +0,096): es la comparación más limpia del trabajo, porque el encoder y el texto son los mismos y solo cambia que los pesos se adapten a la tarea. Entre las configuraciones densas congeladas, la mayoría de las diferencias están dentro del ruido.

### 4.4 Resultados por clase

Comparando la ruta C con TF-IDF según el número de proyectos de cada clase en test:

| Tamaño de la clase en test | Clases | F1 medio TF-IDF | F1 medio ruta C | Diferencia | Gana C / gana TF-IDF / empate |
|---|---:|---:|---:|---:|---|
| Grande (> 100) | 16 | 0,570 | 0,576 | +0,006 | 9 / 7 / 0 |
| Mediana (10–100) | 17 | 0,354 | 0,323 | −0,031 | 4 / 13 / 0 |
| Pequeña (< 10) | 6 | 0,117 | 0,093 | −0,024 | 1 / 1 / 4 |
| Total | 39 | 0,406 | 0,391 | −0,015 | 14 / 21 / 4 |

La ruta C empata o gana en las clases grandes y pierde sobre todo en las medianas. Las seis clases pequeñas tienen entre 1 y 9 ejemplos en test, así que su F1 individual es casi ruido, aunque cada una pesa 1/39 en el macro-F1.

![F1 por clase](4_evaluacion_comparativa/resultados/figuras/f1_por_clase_nivel2.png)

<details>
<summary><b>Precisión, recall y F1 de las 39 clases en test (TF-IDF y ruta C)</b></summary>

| Clase de nivel 2 | Proyectos en test | TF-IDF: P | R | F1 | Ruta C: P | R | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| biological sciences | 520 | 0,67 | 0,61 | 0,64 | 0,63 | 0,65 | 0,64 |
| computer and information sciences | 437 | 0,60 | 0,53 | 0,56 | 0,61 | 0,50 | 0,55 |
| physical sciences | 392 | 0,66 | 0,65 | 0,65 | 0,55 | 0,74 | 0,63 |
| environmental engineering | 304 | 0,56 | 0,62 | 0,59 | 0,60 | 0,62 | 0,61 |
| electrical engineering, electronic engineering, information engineering | 287 | 0,51 | 0,48 | 0,49 | 0,57 | 0,50 | 0,53 |
| basic medicine | 287 | 0,57 | 0,61 | 0,59 | 0,58 | 0,67 | 0,62 |
| economics and business | 285 | 0,66 | 0,51 | 0,57 | 0,66 | 0,57 | 0,61 |
| clinical medicine | 283 | 0,55 | 0,64 | 0,59 | 0,61 | 0,62 | 0,61 |
| chemical sciences | 238 | 0,52 | 0,46 | 0,49 | 0,43 | 0,44 | 0,44 |
| sociology | 211 | 0,50 | 0,43 | 0,46 | 0,54 | 0,45 | 0,49 |
| social geography | 172 | 0,56 | 0,62 | 0,59 | 0,61 | 0,66 | 0,63 |
| earth and related environmental sciences | 153 | 0,55 | 0,65 | 0,60 | 0,55 | 0,45 | 0,49 |
| materials engineering | 144 | 0,40 | 0,49 | 0,44 | 0,47 | 0,59 | 0,52 |
| mathematics | 140 | 0,71 | 0,69 | 0,70 | 0,66 | 0,66 | 0,66 |
| political sciences | 127 | 0,51 | 0,55 | 0,53 | 0,56 | 0,57 | 0,56 |
| medical biotechnology | 106 | 0,59 | 0,67 | 0,63 | 0,66 | 0,58 | 0,61 |
| health sciences | 93 | 0,36 | 0,34 | 0,35 | 0,47 | 0,33 | 0,39 |
| mechanical engineering | 85 | 0,31 | 0,36 | 0,34 | 0,36 | 0,32 | 0,34 |
| agriculture, forestry, and fisheries | 69 | 0,36 | 0,46 | 0,40 | 0,37 | 0,38 | 0,37 |
| history and archaeology | 52 | 0,38 | 0,58 | 0,46 | 0,32 | 0,50 | 0,39 |
| civil engineering | 48 | 0,35 | 0,35 | 0,35 | 0,35 | 0,27 | 0,31 |
| languages and literature | 46 | 0,50 | 0,63 | 0,56 | 0,57 | 0,50 | 0,53 |
| psychology | 43 | 0,28 | 0,26 | 0,27 | 0,34 | 0,23 | 0,28 |
| nanotechnology | 37 | 0,36 | 0,46 | 0,40 | 0,33 | 0,43 | 0,38 |
| philosophy, ethics and religion | 35 | 0,55 | 0,69 | 0,61 | 0,47 | 0,49 | 0,48 |
| other engineering and technologies | 33 | 0,32 | 0,36 | 0,34 | 0,25 | 0,18 | 0,21 |
| arts | 29 | 0,44 | 0,41 | 0,43 | 0,25 | 0,41 | 0,31 |
| law | 22 | 0,44 | 0,36 | 0,40 | 0,30 | 0,36 | 0,33 |
| educational sciences | 20 | 0,40 | 0,40 | 0,40 | 0,50 | 0,20 | 0,29 |
| animal and dairy science | 20 | 0,29 | 0,45 | 0,35 | 0,35 | 0,40 | 0,37 |
| chemical engineering | 19 | 0,29 | 0,11 | 0,15 | 0,50 | 0,05 | 0,10 |
| medical engineering | 19 | 0,13 | 0,11 | 0,12 | 0,29 | 0,42 | 0,34 |
| industrial biotechnology | 14 | 0,11 | 0,07 | 0,09 | 0,10 | 0,07 | 0,08 |
| other humanities | 9 | 1,00 | 0,11 | 0,20 | 0,22 | 0,22 | 0,22 |
| media and communications | 6 | 0,00 | 0,00 | 0,00 | 0,00 | 0,00 | 0,00 |
| agricultural biotechnology | 5 | 0,00 | 0,00 | 0,00 | 0,00 | 0,00 | 0,00 |
| environmental biotechnology | 4 | 0,00 | 0,00 | 0,00 | 0,00 | 0,00 | 0,00 |
| veterinary sciences | 3 | 1,00 | 0,33 | 0,50 | 0,33 | 0,33 | 0,33 |
| other medical sciences | 1 | 0,00 | 0,00 | 0,00 | 0,00 | 0,00 | 0,00 |

El resto de modelos está en [`comparacion_por_clase.csv`](4_evaluacion_comparativa/resultados/comparacion_por_clase.csv).

</details>

| Modelo | Clases de nivel 2 nunca predichas en test |
|---|---|
| LinearSVC · TF-IDF | 4 |
| Fine-tuning · MiniLM (ruta C) | 3 |
| MLP · Word2Vec | 6 |
| MLP · MiniLM congelado | 9, tres de ellas con 14–19 ejemplos en test |
| LinearSVC sobre representaciones densas | 0 |

Las MLP tienen más accuracy que los LinearSVC densos (0,48 frente a 0,39 con Word2Vec y 0,43 con MiniLM), pero esa ventaja no se traslada al macro-F1: sube 0,028 con Word2Vec y baja 0,026 con MiniLM, porque dejan de predecir varias clases. No se debe solo a no ponderar las clases: en la ruta A, las variantes ponderadas obtuvieron el mismo macro-F1 (§3.1). En la ruta B influye además el batch (§3.2). Es un ejemplo directo de por qué no se puede seleccionar con accuracy.

### 4.5 Nivel 1 frente a nivel 2

Ranking de modelos en test («>»: distinguible del siguiente tras Holm; «≈»: no distinguible; BERT-Tiny excluido):

| Nivel | Orden (macro-F1) |
|---|---|
| 2 | TF-IDF (0,406) ≈ ruta C (0,391) > LinearSVC·MiniLM (0,321) ≈ MLP·Word2Vec (0,306) ≈ MLP·MiniLM (0,296) ≈ LinearSVC·Word2Vec (0,278) |
| 1 | Ruta C (0,666) > TF-IDF (0,633) > MLP·Word2Vec (0,592) ≈ MLP·MiniLM (0,588) ≈ LinearSVC·MiniLM (0,584) ≈ LinearSVC·Word2Vec (0,582) |

La cadena «≈» compara vecinos: en nivel 2, LinearSVC·MiniLM sí supera a LinearSVC·Word2Vec (+0,044).

| Comparación (nivel 1) | Diferencia | IC 95 % | p (Holm) |
|---|---:|---|---:|
| Ruta C − TF-IDF | +0,033 | [0,017; 0,049] | < 0,001 |
| Ruta C − LinearSVC · MiniLM congelado | +0,082 | [0,065; 0,098] | < 0,001 |
| Ruta C − MLP · MiniLM congelado | +0,077 | [0,056; 0,098] | < 0,001 |
| TF-IDF − MLP · Word2Vec (mejor denso congelado) | +0,041 | [0,022; 0,061] | < 0,001 |
| Entre las cuatro configuraciones densas congeladas | ≤ +0,010 | todos contienen el 0 | 1,0 |

Ranking de las tres representaciones dentro de cada algoritmo:

| Algoritmo | Nivel 2 | Nivel 1 |
|---|---|---|
| LinearSVC | TF-IDF > MiniLM > Word2Vec (0,406 / 0,321 / 0,278) | TF-IDF > MiniLM ≈ Word2Vec (0,633 / 0,584 / 0,582) |
| MLP | Word2Vec ≈ MiniLM (0,306 / 0,296) | Word2Vec ≈ MiniLM (0,592 / 0,588) |

F1 por clase en nivel 1, ruta C frente a TF-IDF:

| Clase de nivel 1 | Proyectos en test | F1 TF-IDF | F1 ruta C |
|---|---:|---:|---:|
| natural sciences | 1 880 | 0,707 | **0,757** |
| engineering and technology | 994 | 0,644 | **0,678** |
| social sciences | 886 | 0,638 | **0,684** |
| medical and health sciences | 770 | 0,734 | **0,760** |
| humanities | 171 | 0,662 | **0,665** |
| agricultural sciences | 97 | 0,412 | **0,449** |

Entrenar un modelo propio de nivel 1 importa. Si se lleva la predicción de nivel 2 a su categoría padre, el resultado cambia:

| Modelo | Macro-F1 N1 implícito (desde nivel 2) | Macro-F1 N1 con modelo propio |
|---|---:|---:|
| Fine-tuning · MiniLM (ruta C) | 0,644 | 0,666 |
| LinearSVC · TF-IDF | 0,651 | 0,633 |

El ranking cambia en la cabeza. En nivel 2, TF-IDF y la ruta C no se distinguen; en nivel 1, la ruta C es la mejor, con ventaja significativa y en las seis clases. Lo que no cambia es que ambas quedan por encima de todas las configuraciones densas congeladas, que en nivel 1 se igualan: la ventaja de MiniLM sobre Word2Vec con LinearSVC pasa de +0,044 a +0,002 (IC [−0,010; 0,014]). Una explicación plausible, no verificada, es el tamaño de las clases: con 6 clases y cientos de ejemplos por clase desaparecen las clases medianas y pequeñas en las que la ruta C perdía en nivel 2 (§4.4).

![Matrices de confusión de nivel 1](4_evaluacion_comparativa/resultados/figuras/cm_nivel1_mejores.png)

### 4.6 Matrices de confusión

Se muestran para el mejor modelo de cada familia según validation. Las filas están normalizadas y las clases de nivel 2 se agrupan por su rama de nivel 1: los recuadros marcan las clases hermanas.

Mejor configuración (ruta C, fine-tuning de MiniLM):

![Matriz de confusión de la ruta C](4_evaluacion_comparativa/resultados/figuras/cm_n2_Fine-tuning_MiniLM_ajustado.png)

| LinearSVC · TF-IDF | MLP · Word2Vec |
|---|---|
| ![Matriz de confusión de TF-IDF](4_evaluacion_comparativa/resultados/figuras/cm_n2_LinearSVC_TF-IDF.png) | ![Matriz de confusión de MLP sobre Word2Vec](4_evaluacion_comparativa/resultados/figuras/cm_n2_MLP_Word2Vec.png) |

Pares más confundidos por la ruta C («otra asignada»: parte de esos errores en que la clase predicha es otra categoría del proyecto):

| Real → predicha | Errores | ¿Hermanas? | Otra asignada |
|---|---:|---|---:|
| *clinical medicine* → *basic medicine* | 38 | sí | 50 % |
| *basic medicine* → *biological sciences* | 38 | no | 74 % |
| *electrical engineering…* → *physical sciences* | 35 | no | 37 % |
| *biological sciences* → *physical sciences* | 32 | sí | 38 % |
| *chemical sciences* → *physical sciences* | 31 | sí | 55 % |
| *computer and information sciences* → *electrical engineering…* | 29 | no | 45 % |

### 4.7 Errores y taxonomía

Para cada modelo de nivel 2 en test: el porcentaje de errores entre clases hermanas (entre paréntesis, el esperado si la clase errónea se eligiera con la frecuencia de predicción del propio modelo), el porcentaje de errores en que la predicción es otra categoría que el proyecto sí tiene, y la accuracy si se aceptara cualquiera de sus categorías.

| Modelo | Errores entre hermanas (azar) | Errores = otra categoría del proyecto | Accuracy oficial | Accuracy con cualquier categoría |
|---|---|---:|---:|---:|
| Fine-tuning · MiniLM (ruta C) | 34 % (21 %) | 47 % | 0,550 | 0,761 |
| LinearSVC · TF-IDF | 33 % (21 %) | 52 % | 0,546 | 0,782 |
| MLP · MiniLM congelado | 35 % (21 %) | 47 % | 0,483 | 0,728 |
| MLP · Word2Vec | 35 % (21 %) | 46 % | 0,482 | 0,719 |
| LinearSVC · MiniLM congelado | 33 % (19 %) | 41 % | 0,427 | 0,662 |
| LinearSVC · Word2Vec | 34 % (19 %) | 34 % | 0,385 | 0,593 |
| Baseline mayoritaria (referencia) | 32 % (32 %) | 12 % | 0,108 | 0,213 |

Un tercio de los errores cae entre clases hermanas, frente a un 20 % esperable al azar. Los otros dos tercios cruzan de rama, sobre todo entre medicina y biología y entre informática, ingeniería eléctrica y física (§4.6): son fronteras interdisciplinares que la taxonomía separa en ramas distintas. Más revelador es que casi la mitad de los errores de los dos mejores modelos predicen una categoría que el proyecto sí tiene asignada, frente al 12 % del baseline. Buena parte del error no es del modelo, sino de la etiqueta única. La accuracy que acepta cualquier categoría es solo una cota superior, porque el protocolo exige la primera.

![Errores y taxonomía](4_evaluacion_comparativa/resultados/figuras/errores_taxonomia.png)

## 5. Extensiones

Se desarrollan dos de las extensiones propuestas en el enunciado: la 6, *¿La estructura no supervisada recupera la taxonomía?* (§5.1), y la 8, *Comparación de embeddings contextuales* (§5.2). En los nombres de archivos y en las figuras aparecen como `ext5` y «ext. 4», la numeración interna del equipo.

### 5.1 Extensión 6 · Clustering frente a la taxonomía

Los embeddings congelados de train se agruparon con MiniBatchKMeans (k = 39, sin etiquetas) y se asignaron grupos a validation; después se analizó dónde discrepan los grupos de EuroSciVoc. No se reentrena nada y no se usa test.

| Encoder | ARI N2 | NMI N2 | ARI N1 | NMI N1 | Homogeneidad N2 | Completitud N2 |
|---|---:|---:|---:|---:|---:|---:|
| MiniLM | 0,093 | 0,301 | 0,037 | 0,187 | 0,323 | 0,281 |
| BERT-Tiny | 0,095 | 0,283 | 0,041 | 0,185 | 0,306 | 0,263 |

<img src="2_representaciones_y_clasificacion/figuras/comparacion_clustering.png" alt="ARI y NMI por encoder" width="560">

| MiniLM | BERT-Tiny |
|---|---|
| ![Grupos de MiniLM proyectados con PCA](2_representaciones_y_clasificacion/figuras/visualizacion_clustering_minilm.png) | ![Grupos de BERT-Tiny proyectados con PCA](2_representaciones_y_clasificacion/figuras/visualizacion_clustering_bert.png) |

La proyección a dos dimensiones es solo orientativa, pero ya se ve que los grupos se solapan en los dos encoders.

Todos los valores están muy por encima del azar (con los grupos permutados, el percentil 97,5 es ARI ≤ 0,001 y NMI ≤ 0,047), pero el acuerdo es bajo: los grupos reflejan cierta estructura temática, no la taxonomía. Frente al nivel 1, el ARI es menor, en parte porque comparar 39 grupos con 6 clases penaliza el índice.

![Contingencia grupos × clases](4_evaluacion_comparativa/resultados/figuras/ext5_contingencia_grupos_clases.png)

Las clases generalistas se reparten entre muchos grupos y las humanidades son las más compactas:

| Clase de nivel 2 | Grupos para reunir el 80 % | Fracción en el grupo principal |
|---|---:|---:|
| computer and information sciences | 13 | 0,14 |
| biological sciences | 13 | 0,15 |
| social geography | 12 | 0,16 |
| chemical sciences | 12 | 0,25 |
| physical sciences | 11 | 0,18 |
| economics and business | 11 | 0,21 |
| law | 3 | 0,50 |
| philosophy, ethics and religion | 3 | 0,60 |
| history and archaeology | 2 | 0,71 |

La pureza media de los grupos es 0,40 en nivel 2 y 0,61 en nivel 1. En 20 de los 39 grupos, las dos clases principales son hermanas. En 38 de 39, los proyectos minoritarios del grupo tienen la clase mayoritaria entre sus categorías con más frecuencia que en el conjunto de la partición; por ejemplo, el 45 % frente al 2 % en un grupo de historia y el 35 % frente al 3 % en uno de agricultura. Muchas «mezclas» son proyectos interdisciplinares que la regla de la primera categoría reparte entre clases distintas.

![Pureza y multietiqueta](4_evaluacion_comparativa/resultados/figuras/ext5_pureza_y_multietiqueta.png)

Por último, para los 741 pares de clases se comparó la similitud de su reparto por grupos con su tasa de confusión en validation:

| Clasificador | ρ de Spearman |
|---|---:|
| LinearSVC · MiniLM congelado | 0,68 |
| LinearSVC · TF-IDF | 0,56 |
| Fine-tuning · MiniLM (ruta C) | 0,54 |

En los tres casos p < 1e-50, y la similitud media de los pares hermanos es 0,39 frente a 0,16 de los no hermanos. Las clases que los modelos confunden son, en buena medida, las que ya están mezcladas sin usar etiquetas. Que la correlación siga siendo alta con TF-IDF y con la ruta C indica que la dificultad está en las propias clases y no solo en un modelo.

![Clustering frente a confusión](4_evaluacion_comparativa/resultados/figuras/ext5_clustering_vs_confusion.png)

Limitaciones: una sola ejecución de k-means (semilla 42), k fijado en 39, solo hay grupos de validation, se usan embeddings congelados y las correlaciones son descriptivas.

### 5.2 Extensión 8 · Comparación de embeddings contextuales

¿Cuánto depende el resultado del encoder elegido? Se repite el experimento de MiniLM con otro encoder congelado, BERT-Tiny, manteniendo todo lo demás: mismo texto original, misma media de la última capa, mismo límite de 512 tokens (se truncan los mismos 28 resúmenes), misma partición, mismo LinearSVC y misma búsqueda de C.

| | MiniLM | BERT-Tiny |
|---|---:|---:|
| Capas / dimensiones | 6 / 384 | 2 / 128 |
| Macro-F1 nivel 2, validation | **0,325** | 0,224 |
| Macro-F1 nivel 2, test | **0,321** | 0,235 |
| Accuracy nivel 2, test | **0,427** | 0,324 |
| Macro-F1 nivel 1, test | **0,584** | 0,552 |
| ARI / NMI del clustering, nivel 2 | 0,093 / 0,301 | 0,095 / 0,283 |
| Pureza media de los grupos, nivel 2 | 0,40 | 0,34 |
| Extracción en CPU | 14 695 s | 602 s |

<img src="2_representaciones_y_clasificacion/figuras/comparacion_encoders.png" alt="Comparación de encoders congelados" width="560">

| Diferencia MiniLM − BERT-Tiny en test | Macro-F1 | IC 95 % | p (Holm) |
|---|---:|---|---:|
| Nivel 2 | +0,087 | [0,073; 0,100] | < 0,001 |
| Nivel 1 | +0,032 | [0,018; 0,047] | < 0,001 |

- **La elección del encoder sí importa.** MiniLM gana en los dos niveles y la diferencia es mayor que la incertidumbre del test. En nivel 2 es casi tres veces la de nivel 1, coherente con que separar 39 clases exija más de la representación que separar 6.
- **El encoder pequeño no compensa.** BERT-Tiny extrae los vectores unas 24 veces más rápido, pero queda también por debajo de Word2Vec con el mismo clasificador (0,278 en nivel 2 y 0,582 en nivel 1).
- **Sin etiquetas, la diferencia casi desaparece.** El acuerdo de los grupos con la taxonomía es similar en ambos, aunque los de MiniLM son algo más puros. La ventaja de MiniLM aparece sobre todo al entrenar un clasificador con etiquetas.

Limitaciones: son solo dos encoders y difieren a la vez en tamaño, dimensiones y preentrenamiento, así que la comparación no aísla una causa. SciBERT, que sería la comparación de dominio interesante, no se ejecutó.

## 6. Conclusiones

1. **La mejor configuración depende del nivel.** En nivel 2, TF-IDF + LinearSVC (0,406) y el fine-tuning de MiniLM (0,391) no se distinguen; por validation la mejor es la ruta C, aunque su cifra es optimista. En nivel 1, el fine-tuning gana con claridad (0,666 frente a 0,633, significativo tras Holm).
2. **Adaptar el encoder aporta más que cambiar el clasificador.** El mismo MiniLM mejora 0,07–0,10 al pasar de congelado a ajustado en nivel 2, y 0,08 en nivel 1. Sin ajuste, los embeddings contextuales no alcanzan a TF-IDF.
3. **Las MLP sobre vectores congelados solo mejoran al clasificador lineal con Word2Vec** (+0,028 de macro-F1, significativo); con MiniLM no (−0,026, no significativo tras Holm). En accuracy ganan en los dos casos, pero dejan de predecir clases enteras, y la ponderación de clases no lo corrigió.
4. **TF-IDF + LinearSVC es muy competitivo para el nivel 2**: se entrena en minutos en CPU y es interpretable, mientras que el fine-tuning necesitó GPU y 25 runs de búsqueda. Para el nivel 1, el fine-tuning compensa.
5. **Gran parte del error restante es ambigüedad de la etiqueta.** Casi la mitad de los fallos de los mejores modelos son otra categoría válida del proyecto, y el clustering sin etiquetas mezcla las mismas clases. Un planteamiento multietiqueta sería más fiel al problema.
6. **La elección del encoder congelado también importa.** MiniLM supera a BERT-Tiny en 0,087 de macro-F1 en nivel 2, una mejora del mismo orden que la de ajustarlo (+0,070 frente al mismo clasificador lineal). Aun así, sin ajustar queda lejos de TF-IDF.

## 7. Limitaciones

- La mayoría de los modelos usa una sola semilla y las búsquedas de hiperparámetros son desiguales: la ruta C eligió el máximo de 25 runs y pasa de 0,424 en validation a 0,391 en test.
- El bootstrap mide la incertidumbre del test, no la del entrenamiento.
- El batch de la ruta B se fijó antes de comparar tamaños, y es la causa más probable de que quede por debajo de LinearSVC con MiniLM (§3.2).
- Algunos hiperparámetros elegidos están en el extremo de su rejilla: C = 0,1 en las representaciones densas, y lr y batch en la ruta C.
- El modelo de nivel 1 de la ruta C reutiliza los hiperparámetros de nivel 2, sin búsqueda propia.
- La regla de la primera categoría elige una entre varias correctas en dos de cada tres proyectos, y hay clases con 1–9 ejemplos en test.
- Los códigos EuroSciVoc se asignan en parte de forma automática a partir del texto, lo que puede favorecer a representaciones léxicas como TF-IDF; no lo hemos podido cuantificar.
- Las curvas de nivel 2 de las rutas A y B proceden de un reentrenamiento con la misma configuración y semilla.
- De la ruta C de nivel 2 se incluyen las predicciones, los logits y los historiales, pero no los pesos del modelo final. De la ruta A no se conservan los resultados de la muestra inicial de 20 configuraciones, solo los de las tres finalistas.

## 8. Reproducción

### 8.1 Estructura del repositorio

```text
Trabajo-Final-Tratamiento-de-Datos/
├── 1_datos_y_eda/
│   ├── codigo_parte1.ipynb          etiquetas, partición, EDA y baseline
│   ├── figuras/
│   └── resultados_parte1/           ← release resultados_parte1
├── 2_representaciones_y_clasificacion/
│   ├── ejecutar_experimentos.py     punto de entrada
│   ├── preprocesamiento.py          tokenización, stopwords y stemming
│   ├── representaciones_texto.py    TF-IDF, Word2Vec y encoders congelados
│   ├── clasificacion_texto.py       búsqueda de C y evaluación de LinearSVC
│   ├── analisis_encoders_clustering.py
│   ├── figuras/
│   └── resultados/                  ← release resultados_parte2
├── 3_redes_neuronales/
│   ├── parte3/                      datos, modelos, pérdidas, entrenamiento y evaluación
│   ├── ruta_a/  ruta_b/  ruta_c/    búsqueda, entrenamiento e inferencia de cada ruta
│   ├── tests/
│   └── resultados/                  checkpoints, configuraciones e historiales
├── 4_evaluacion_comparativa/
│   ├── parte4_evaluacion.ipynb
│   ├── ext5_discrepancias.ipynb
│   └── resultados/                  predicciones, tablas y figuras
├── README.md
└── requirements.txt
```

### 8.2 Releases

| Release | Contenido | Se descomprime en |
|---|---|---|
| [`resultados_parte1`](https://github.com/alejandro-exe/Trabajo-Final-Tratamiento-de-Datos/releases/tag/resultados_parte1) (`resultados_parte1.zip`, 26 MB) | Proyectos etiquetados (`prepared_projects.csv`), partición común (`splits.csv`), baseline y tablas del análisis exploratorio | `1_datos_y_eda/` |
| [`resultados_parte2`](https://github.com/alejandro-exe/Trabajo-Final-Tratamiento-de-Datos/releases/tag/resultados_parte2) (`resultados.zip`, 146 MB) | Orden de clases e índices comunes; matrices TF-IDF, Word2Vec, MiniLM y BERT-Tiny; vectorizador, modelo Word2Vec y clasificadores; búsquedas, métricas, predicciones y grupos del clustering | `2_representaciones_y_clasificacion/` |

### 8.3 Preparación

```bash
git clone https://github.com/alejandro-exe/Trabajo-Final-Tratamiento-de-Datos.git
cd Trabajo-Final-Tratamiento-de-Datos
pip install -r requirements.txt openpyxl pytest

# Releases
BASE=https://github.com/alejandro-exe/Trabajo-Final-Tratamiento-de-Datos/releases/download
curl -L -O $BASE/resultados_parte1/resultados_parte1.zip
curl -L -O $BASE/resultados_parte2/resultados.zip
unzip resultados_parte1.zip -d 1_datos_y_eda
unzip resultados.zip -d 2_representaciones_y_clasificacion
```

Las partes 3 y 4 buscan los ficheros con los nombres de carpeta que se usaron durante el desarrollo. Para ejecutarlas hay que crear una vez estos enlaces simbólicos en la copia local (Linux, macOS o Colab; en Windows, desde WSL):

```bash
ln -s 1_datos_y_eda "andrea (PARTE 1)"
ln -s 2_representaciones_y_clasificacion "dani (PARTE 2)"
ln -s 3_redes_neuronales "jesus (PARTE 3)"
ln -s 4_evaluacion_comparativa "alex (PARTE 4)"
ln -s resultados_parte1 1_datos_y_eda/resultados_persona1
```

Con esto, las partes 2, 3 y 4 se pueden ejecutar por separado, sin repetir las anteriores.

### 8.4 Ejecución

Todos los comandos se lanzan desde la raíz del repositorio.

**Parte 1.** `codigo_parte1.ipynb` está preparado para Google Colab. Necesita `projects.xlsx` y `SciVocCodes.xlsx`, los ficheros del enunciado (construidos a partir de [CORDIS H2020](https://data.europa.eu/data/datasets/cordish2020projects)), dentro de una subcarpeta `H2020/`. Hay que cambiar la variable `carpeta`, al principio del cuaderno, por la ruta que la contiene; los resultados se guardan en `resultados/`, dentro de esa misma ruta. Para ejecutarlo en local basta con omitir además la primera celda, que monta Google Drive.

**Parte 2.** TF-IDF y Word2Vec tardan unos minutos en CPU; MiniLM, unas 4 horas.

```bash
python 2_representaciones_y_clasificacion/ejecutar_experimentos.py --representacion todas --clustering \
    --datos 1_datos_y_eda/resultados_parte1
python 2_representaciones_y_clasificacion/ejecutar_experimentos.py --representacion contextual \
    --encoder google/bert_uncased_L-2_H-128_A-2 --nombre bert --clustering \
    --datos 1_datos_y_eda/resultados_parte1
```

**Parte 3.** Salvo la búsqueda de la ruta B, los scripts de entrenamiento exigen TensorBoard abierto en el puerto 6006. Entrenar la ruta C necesita GPU. Para repetir los modelos finales hay que ajustar dos valores en la cabecera de los scripts:

- **Ruta A:** añadir la semilla 42, la del modelo final, a `SEEDS` en `buscar_hiperparametros_ruta_a.py`.
- **Ruta C:** poner `BATCH_SIZE = 8`, el de la configuración elegida, en `entrenar_ruta_c.py`; el fichero conserva el valor 32 de otra prueba.

Las métricas pueden variar unas milésimas según el hardware: las cifras de este informe salen de los checkpoints guardados.

```bash
python -m tensorboard.main --logdir 3_redes_neuronales/resultados_temporales/tensorboard --port 6006

# En otra terminal: búsquedas con varias semillas (A y B) y modelo final de la ruta C
python 3_redes_neuronales/ruta_a/buscar_hiperparametros_ruta_a.py
python 3_redes_neuronales/ruta_b/buscar_hiperparametros_ruta_b.py
python 3_redes_neuronales/ruta_c/entrenar_ruta_c.py

# Inferencia desde un checkpoint guardado, sin entrenar (aquí, ruta A de nivel 2)
python 3_redes_neuronales/ruta_a/inferir_ruta_a.py --split test --device cpu --output-dir inferencia \
    --checkpoint 3_redes_neuronales/resultados/ruta_a/finalistas_grid_v1/cfg-7d439288b9539b7e-s42-best-e27/best_model.pt

# Pruebas unitarias
python -m pytest 3_redes_neuronales/tests
```

**Parte 4.** Usa las predicciones guardadas y la release `resultados_parte2`. Los dos cuadernos tardan en torno a un minuto en CPU y regeneran sus tablas y figuras en `4_evaluacion_comparativa/resultados/`.

```bash
jupyter nbconvert --to notebook --execute --inplace 4_evaluacion_comparativa/parte4_evaluacion.ipynb
jupyter nbconvert --to notebook --execute --inplace 4_evaluacion_comparativa/ext5_discrepancias.ipynb
```

## 9. Autoría y créditos

| Integrante | Contribución |
|---|---|
| Andrea Medrano Romera | Carga y control de calidad de los datos, jerarquía y etiquetado, partición, análisis exploratorio y baseline |
| Daniel Fernández Alonso | Preprocesado del texto, representaciones TF-IDF, Word2Vec y embeddings contextuales, clasificación con LinearSVC, comparación de encoders (extensión 8) y clustering de los embeddings contextuales (extensión 6) |
| Jesús Lapastora Núñez | Redes neuronales en PyTorch (rutas A y B), fine-tuning de MiniLM (ruta C), búsquedas de hiperparámetros multisemilla y Taguchi, modelos de nivel 1 e inferencia |
| Alejandro Tolosa Cabrero | Evaluación conjunta de todos los modelos, nivel 1 de los modelos lineales, bootstrap pareado con corrección de Holm, análisis de errores sobre la taxonomía, análisis de discrepancias entre clustering y taxonomía (extensión 6) e integración del informe |

**Material externo.** Datos de CORDIS H2020 y taxonomía EuroSciVoc proporcionados en el enunciado; modelos preentrenados [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) y [`google/bert_uncased_L-2_H-128_A-2`](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2); librerías pandas, NumPy, SciPy, scikit-learn, NLTK, gensim, PyTorch, Hugging Face Transformers, matplotlib y wordcloud.

**Herramientas de IA.** En la parte de representaciones se usó ChatGPT (OpenAI) como apoyo para generar y revisar partes del código, aclarar errores y documentar. En la de redes neuronales se usó el agente de código Codex (OpenAI), y en la de evaluación, Claude (Anthropic), como apoyo para escribir código y redactar. Claude se usó también para revisar el repositorio y completar este README. Las cifras proceden de la ejecución del código, y las decisiones metodológicas son del equipo.
