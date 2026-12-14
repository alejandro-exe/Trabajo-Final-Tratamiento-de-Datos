# Clasificación temática de proyectos H2020 en la taxonomía EuroSciVoc

Andrea Medrano Romera · Daniel Fernández Alonso · Jesús Lapastora Núñez · Alejandro Tolosa Cabrero

Trabajo final de Tratamiento de Datos. El objetivo es predecir, a partir del resumen de un proyecto H2020 (CORDIS), su disciplina científica en la taxonomía EuroSciVoc. La tarea principal es el nivel 2 (39 clases); el nivel 1 (6 clases) sirve como comparación. Se comparan tres representaciones del texto (TF-IDF, Word2Vec y embeddings de MiniLM) con un clasificador lineal, redes neuronales en PyTorch y el ajuste fino de un Transformer. La evaluación usa macro-F1 sobre un conjunto de test que no interviene en ninguna decisión, con bootstrap pareado y un análisis de los errores sobre la propia taxonomía.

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

El fichero de proyectos tiene 35 378 filas y 19 variables, sin filas ni identificadores duplicados. Cada proyecto trae uno o varios códigos EuroSciVoc. Para construir la etiqueta se recorren sus códigos en el orden original y se toma la primera categoría que tiene ancestro de nivel 2; su raíz da la etiqueta de nivel 1. La entrada de los modelos es únicamente el resumen: no se usan `topic` ni otras columnas que puedan revelar la etiqueta.

| Paso | Proyectos | % |
|---|---:|---:|
| Proyectos de partida | 35 378 | 100 |
| Sin ningún código EuroSciVoc | −3 326 | 9,40 |
| Con códigos, pero ninguno de nivel 2 | −70 | 0,20 |
| **Proyectos etiquetados** | **31 982** | **90,40** |
| Referencia: mirando solo el primer código | 31 951 | 90,31 |

La cifra orientativa del enunciado (90,31 %) corresponde a mirar solo el primer código. La diferencia son 31 proyectos cuyo primer código es demasiado general, pero que tienen otro posterior válido; se aplica la regla tal como está escrita.

Otras ausencias relevantes: `summary` falta en 1 proyecto, `publicationID` en el 51,35 %, `patentID` en el 97,52 % y `masterCall` en el 57,54 %.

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
| ![Clases de nivel 2](<figuras/clases_nivel2.png>) | ![Clases de nivel 1](<figuras/clases_nivel1.png>) |
| ![Longitud de los resúmenes](<figuras/longitud_resumenes.png>) | ![Proyectos por año](<figuras/proyectos_por_anio.png>) |
| ![Países coordinadores](<figuras/paises.png>) | ![Términos frecuentes](<figuras/terminos_frecuentes.png>) |

![Nube de palabras](<figuras/nube_palabras.png>)

## 2. Representaciones y clasificador lineal

Todo lo que se aprende del corpus (vocabulario, IDF, Word2Vec y escaladores) se ajusta solo con train. Validation sirve para elegir el hiperparámetro C y test se predice una sola vez con el C elegido.

| Representación | Decisiones principales |
|---|---|
| TF-IDF | Minúsculas, palabras alfabéticas de 3 o más letras, sin stopwords inglesas y con stemming Snowball. Unigramas y bigramas, `min_df=5`, `max_df=0.8`, frecuencia sublineal y normalización L2. 119 739 términos en matrices dispersas |
| Word2Vec | Skip-gram entrenado solo con train (100 dimensiones, ventana 5, `min_count=5`, 5 épocas). Cada documento es la media de sus palabras conocidas, después escalada. Vocabulario de 18 892 términos; el 3,0 % de los tokens de validation son desconocidos |
| MiniLM congelado | [`all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) sobre el texto original, con pesos congelados. Media de la última capa sin *padding* (384 dimensiones). Hasta 512 tokens: solo 28 de 31 982 resúmenes se truncan |
| BERT-Tiny congelado (extensión) | [`bert_uncased_L-2_H-128_A-2`](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2) (2 capas y 128 dimensiones), con el mismo procedimiento |

Sobre cada representación se entrena un LinearSVC con `class_weight="balanced"`, eligiendo C ∈ {0,1; 1; 10} con el macro-F1 de validation (en caso de empate, el menor C).

| Representación | C | Macro-F1 validation | Accuracy validation | Macro-F1 test | Accuracy test |
|---|---:|---:|---:|---:|---:|
| TF-IDF | 1 | **0,4120** | **0,5295** | **0,4062** | **0,5465** |
| MiniLM congelado | 0,1 | 0,3253 | 0,4173 | 0,3214 | 0,4275 |
| Word2Vec | 0,1 | 0,2761 | 0,3700 | 0,2776 | 0,3854 |
| BERT-Tiny congelado (extensión) | 1 | 0,2236 | 0,3077 | 0,2349 | 0,3239 |

| | |
|---|---|
| ![Comparación de representaciones](<figuras/comparacion_representaciones.png>) | ![Comparación de encoders](<figuras/comparacion_encoders.png>) |

TF-IDF gana con claridad, y validation y test casi coinciden. En resúmenes técnicos, los términos de dominio muy específicos discriminan mucho y un modelo lineal los aprovecha bien. Word2Vec pierde el orden al promediar y se entrenó con un corpus pequeño; MiniLM aporta contexto, pero sus pesos no están adaptados a la tarea. MiniLM admite 512 posiciones, aunque su configuración habitual en SentenceTransformers limita a 256; aquí se usaron 512. En CPU, extraer TF-IDF tardó 105 s y extraer MiniLM, 14 695 s.

## 3. Redes neuronales

Las tres rutas siguen las mismas reglas: selección solo por macro-F1 de validation, se guarda el mejor checkpoint por época (no la última) y test se evalúa una única vez con el modelo ya fijado. Nivel 1 y nivel 2 son experimentos independientes. La pérdida es `CrossEntropyLoss` y los entrenamientos se hicieron en una GPU NVIDIA RTX 5070 de 12 GB.

### 3.1 Ruta A · MLP sobre Word2Vec

Tras tres runs manuales se evaluó una muestra reproducible de 20 configuraciones de un espacio de 30 720, y las tres finalistas se repitieron con cinco semillas:

| Finalista | Macro-F1 validation (media ± desviación) |
|---|---:|
| 1 (elegida, sin ponderación de clases) | 0,2936 ± 0,0033 |
| 2 (`class_weight="balanced"`) | 0,2933 ± 0,0019 |
| 3 (`class_weight="balanced"`) | 0,2931 ± 0,0031 |

Las diferencias entre finalistas son menores que la variación entre semillas, así que se eligió la de mejor media y accuracy: 100 → 128 → 39, LeakyReLU, dropout 0,3, Adam con lr 1e-3 y batch 256. El nivel 1 usa la misma configuración.

| Nivel | Época | Macro-F1 validation | Macro-F1 test | Accuracy test |
|---|---:|---:|---:|---:|
| 2 | 27 | 0,296 | 0,306 | 0,482 |
| 1 | 29 | 0,606 | 0,592 | 0,666 |

### 3.2 Ruta B · MLP sobre MiniLM congelado

En exploraciones previas se fijaron AdamW (lr 1e-3, weight decay 1e-2), activación sigmoide, dropout 0,1, sin ponderación y batch 512; con lr 1e-4 el macro-F1 caía a ~0,10. La búsqueda final varió solo el tamaño de la red (5 configuraciones × 5 semillas). Ganó una capa oculta de 256, con un macro-F1 medio de 0,2857 ± 0,0018.

| Nivel | Época | Macro-F1 validation | Macro-F1 test | Accuracy test |
|---|---:|---:|---:|---:|
| 2 | 30 | 0,288 | 0,296 | 0,483 |
| 1 | 26 | 0,606 | 0,588 | 0,652 |

El batch de 512 se fijó porque mejoraba la loss, pero en validation un batch más pequeño daba más macro-F1:

| Batch | Máximo macro-F1 de validation |
|---:|---:|
| 128 | **0,322** |
| 256 | 0,310 |
| 512 | 0,287 |

Con 128, la MLP habría alcanzado a LinearSVC con MiniLM (0,325). No se cambió después de ver test y se recoge como limitación.

![Búsquedas de la ruta C y efecto del batch en la ruta B](<figuras/curvas_busquedas_c_y_batch_b.png>)

### 3.3 Ruta C · fine-tuning de MiniLM

Se ajusta `all-MiniLM-L6-v2` como clasificador con Hugging Face, sobre el texto original (hasta 512 tokens), con AdamW y precisión BF16. Para explorar tasa de aprendizaje, batch, épocas y weight decay con pocos runs se usaron tres diseños Taguchi L9: en el primero, épocas y weight decay quedaron confundidos, así que el segundo fijó 10 épocas; el tercero usó batch 32 con acumulación y terminó 7 de sus 9 runs. Entre los 25 runs completos, solo con validation, ganó lr 5e-5, batch 8, weight decay 0,1 y 10 épocas, con la mejor época en la 8. El nivel 1 usa la misma configuración, sin búsqueda propia.

| Nivel | Época | Macro-F1 validation | Macro-F1 test | Accuracy test |
|---|---:|---:|---:|---:|
| 2 | 8 | 0,424 | 0,391 | 0,550 |
| 1 | 3 | 0,665 | 0,666 | 0,716 |

En la mejor época de nivel 2, el macro-F1 de train es 0,784 frente a 0,424 en validation.

### 3.4 Curvas de aprendizaje

![Curvas de aprendizaje](<figuras/curvas_aprendizaje_finales.png>)

En las rutas A y B, train y validation avanzan juntas y el macro-F1 de validation sigue subiendo despacio al final: no hay sobreajuste, y el límite lo pone la representación (y, en B, el batch). En la ruta C, la loss de validation sube desde la época 3–4 mientras su macro-F1 sigue mejorando hasta la 8: el modelo se vuelve más confiado, y más equivocado cuando falla, pero ordena mejor las clases. Como la métrica del proyecto es macro-F1, se selecciona por ella y no por la loss. En nivel 1 el máximo llega antes, en la época 3.

Las curvas de nivel 2 de las rutas A y B se recuperaron reentrenando la misma configuración y semilla; sus métricas finales coinciden con las del checkpoint (diferencia < 1e-8). El resto son los historiales originales.

## 4. Evaluación

### 4.1 Protocolo

Todos los modelos se comparan sobre los mismos 4 798 proyectos de test, a partir de predicciones de modelos ya fijados. Antes de aceptar las predicciones se comprueba que cubren exactamente la partición, que la etiqueta real coincide con la de referencia y que no hay clases fuera del mapa. Las métricas recalculadas coinciden con las de cada parte. Las predicciones de las rutas A y B se regeneraron desde sus checkpoints finales, sin reentrenar, y son idénticas a las exportadas originalmente; las de la ruta C se obtuvieron de la misma forma y reproducen sus métricas de validation.

Los modelos lineales de nivel 1 repiten el protocolo de nivel 2 cambiando solo la etiqueta (para TF-IDF se eligió C = 0,1).

La métrica principal es **macro-F1**: con 39 clases muy desbalanceadas, la accuracy y el F1 ponderado los dominan las clases grandes, y un modelo podría ignorar las pequeñas sin que se note. La incertidumbre se mide con un **bootstrap pareado**: 2 000 réplicas de test con semilla 42, las mismas para todos los modelos, de modo que cada diferencia se mide sobre los mismos proyectos. Los intervalos son de percentiles al 95 % y las comparaciones se corrigen por **Holm** (21 pares por nivel). Una diferencia se considera real solo si resiste la corrección. El intervalo no recoge la variabilidad por semilla de entrenamiento (≈ 0,002–0,003 en la ruta A) ni el optimismo de la selección.

### 4.2 Resultados globales

| Modelo | Macro-F1 N2 [IC 95 %] | Accuracy N2 | Macro-F1 N1 [IC 95 %] | Accuracy N1 |
|---|---|---:|---|---:|
| LinearSVC · TF-IDF | **0,406** [0,378–0,436] | 0,546 | 0,633 [0,614–0,651] | 0,676 |
| Fine-tuning · MiniLM (ruta C) | 0,391 [0,367–0,418] | **0,550** | **0,666** [0,647–0,684] | **0,716** |
| LinearSVC · MiniLM congelado | 0,321 [0,306–0,335] | 0,427 | 0,584 [0,567–0,602] | 0,632 |
| MLP · Word2Vec (ruta A) | 0,306 [0,289–0,327] | 0,482 | 0,592 [0,570–0,612] | 0,666 |
| MLP · MiniLM congelado (ruta B) | 0,296 [0,281–0,316] | 0,483 | 0,588 [0,566–0,608] | 0,652 |
| LinearSVC · Word2Vec | 0,278 [0,264–0,289] | 0,385 | 0,582 [0,564–0,598] | 0,626 |
| LinearSVC · BERT-Tiny congelado (extensión) | 0,235 [0,223–0,246] | 0,324 | 0,552 [0,535–0,568] | 0,597 |
| Baseline mayoritaria | 0,005 | 0,108 | 0,094 | 0,392 |

Combinaciones evaluadas (macro-F1 de test en nivel 2 y, entre paréntesis, en nivel 1; «—»: no evaluada):

| Representación | LinearSVC | MLP | Fine-tuning |
|---|---|---|---|
| TF-IDF | 0,406 (0,633) | — | — |
| Word2Vec | 0,278 (0,582) | 0,306 (0,592) | — |
| MiniLM congelado | 0,321 (0,584) | 0,296 (0,588) | — |
| MiniLM ajustado | — | — | 0,391 (0,666) |
| BERT-Tiny congelado (extensión) | 0,235 (0,552) | — | — |

| | |
|---|---|
| ![Macro-F1 por nivel](<figuras/macro_f1_niveles.png>) | ![Intervalos bootstrap](<figuras/bootstrap_ic_macro_f1.png>) |

### 4.3 Mejor configuración y diferencias reales

Por validation, la mejor configuración es la ruta C (0,4235), por delante de TF-IDF + LinearSVC (0,4120). Esa cifra es optimista: es el máximo de 25 runs con una sola semilla, y en test baja a 0,391. LinearSVC eligió entre solo 3 valores de C y pasa de 0,412 a 0,406.

La semianchura de los intervalos pareados indica qué diferencia se separa del ruido:

| Nivel | Semianchura del IC 95 % pareado | Mediana |
|---|---|---:|
| 2 | 0,013–0,028 | 0,026 |
| 1 | 0,012–0,023 | — |

Con 4 798 proyectos de test, una diferencia de macro-F1 menor de unas tres centésimas entre modelos de calidad parecida no es interpretable (unas dos en nivel 1).

| Comparación (nivel 2) | Diferencia | IC 95 % | p (Holm) | ¿Real? |
|---|---:|---|---:|---|
| TF-IDF − ruta C | +0,015 | [−0,010; 0,042] | 0,62 | No distinguibles |
| Ruta C − LinearSVC · MiniLM congelado | +0,070 | [0,045; 0,101] | < 0,001 | Sí |
| Ruta C − MLP · MiniLM congelado | +0,096 | [0,067; 0,120] | < 0,001 | Sí |
| TF-IDF − LinearSVC · MiniLM congelado | +0,085 | [0,060; 0,113] | < 0,001 | Sí |
| LinearSVC · MiniLM − LinearSVC · Word2Vec | +0,044 | [0,031; 0,057] | < 0,001 | Sí |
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

![F1 por clase](<figuras/f1_por_clase_nivel2.png>)

| Modelo | Clases de nivel 2 nunca predichas en test |
|---|---|
| LinearSVC · TF-IDF | 4 |
| Fine-tuning · MiniLM (ruta C) | 3 |
| MLP · Word2Vec | 6 |
| MLP · MiniLM congelado | 9, tres de ellas con 14–19 ejemplos en test |
| LinearSVC sobre representaciones densas | 0 |

Las MLP tienen más accuracy que los LinearSVC densos pero menos macro-F1, porque dejan de predecir varias clases. No se debe solo a no ponderar las clases: en la ruta A, las variantes ponderadas obtuvieron el mismo macro-F1 (§3.1). En la ruta B influye además el batch (§3.2). Es un ejemplo directo de por qué no se puede seleccionar con accuracy.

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

![Matrices de confusión de nivel 1](<figuras/cm_nivel1_mejores.png>)

### 4.6 Matrices de confusión

Se muestran para el mejor modelo de cada familia según validation. Las filas están normalizadas y las clases de nivel 2 se agrupan por su rama de nivel 1: los recuadros marcan las clases hermanas.

| | |
|---|---|
| ![Matriz de confusión de la ruta C](<figuras/cm_n2_Fine-tuning_MiniLM_ajustado.png>) | ![Matriz de confusión de TF-IDF](<figuras/cm_n2_LinearSVC_TF-IDF.png>) |

![Matriz de confusión de MLP sobre Word2Vec](<figuras/cm_n2_MLP_Word2Vec.png>)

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

![Errores y taxonomía](<figuras/errores_taxonomia.png>)

## 5. Extensiones

### 5.1 Clustering frente a la taxonomía

Esta es la extensión principal. Los embeddings congelados de train se agruparon con MiniBatchKMeans (k = 39, sin etiquetas) y se asignaron grupos a validation; después se analizó dónde discrepan los grupos de EuroSciVoc. No se reentrena nada y no se usa test.

| Encoder | ARI N2 | NMI N2 | ARI N1 | NMI N1 | Homogeneidad N2 | Completitud N2 |
|---|---:|---:|---:|---:|---:|---:|
| MiniLM | 0,093 | 0,301 | 0,037 | 0,187 | 0,323 | 0,281 |
| BERT-Tiny | 0,095 | 0,283 | 0,041 | 0,185 | 0,306 | 0,263 |

Todos los valores están muy por encima del azar (con los grupos permutados, el percentil 97,5 es ARI ≤ 0,001 y NMI ≤ 0,047), pero el acuerdo es bajo: los grupos reflejan cierta estructura temática, no la taxonomía. Frente al nivel 1, el ARI es menor, en parte porque comparar 39 grupos con 6 clases penaliza el índice.

![Contingencia grupos × clases](<figuras/ext5_contingencia_grupos_clases.png>)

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

La pureza media de los grupos es 0,40 en nivel 2 y 0,62 en nivel 1. En 20 de los 39 grupos, las dos clases principales son hermanas. En 38 de 39, los proyectos minoritarios del grupo tienen la clase mayoritaria entre sus categorías con más frecuencia que en el conjunto de la partición; por ejemplo, el 45 % frente al 2 % en un grupo de historia y el 35 % frente al 3 % en uno de agricultura. Muchas «mezclas» son proyectos interdisciplinares que la regla de la primera categoría reparte entre clases distintas.

![Pureza y multietiqueta](<figuras/ext5_pureza_y_multietiqueta.png>)

Por último, para los 741 pares de clases se comparó la similitud de su reparto por grupos con su tasa de confusión en validation:

| Clasificador | ρ de Spearman |
|---|---:|
| LinearSVC · MiniLM congelado | 0,68 |
| LinearSVC · TF-IDF | 0,56 |
| Fine-tuning · MiniLM (ruta C) | 0,54 |

En los tres casos p < 1e-50, y la similitud media de los pares hermanos es 0,39 frente a 0,16 de los no hermanos. Las clases que los modelos confunden son, en buena medida, las que ya están mezcladas sin usar etiquetas. Que la correlación siga siendo alta con TF-IDF y con la ruta C indica que la dificultad está en las propias clases y no solo en un modelo.

![Clustering frente a confusión](<figuras/ext5_clustering_vs_confusion.png>)

Limitaciones: una sola ejecución de k-means (semilla 42), k fijado en 39, solo hay grupos de validation, se usan embeddings congelados y las correlaciones son descriptivas.

### 5.2 Extensiones exploratorias

Estas extensiones dan una primera respuesta, pero con limitaciones que impiden sacar conclusiones firmes.

**¿Qué aporta el texto?** Un `SGDClassifier` (hinge, `class_weight="balanced"`) para el nivel 2 con tres entradas: solo metadatos (coste, financiación, duración, número de países y país coordinador), solo resumen (TF-IDF de 10 000 términos) y ambos.

| Entrada | Macro-F1 validation | Accuracy validation |
|---|---:|---:|
| Solo metadatos | 0,020 | 0,047 |
| Solo resumen | 0,351 | 0,440 |
| Ambos | 0,338 | 0,432 |

En test, la variante de solo resumen obtiene 0,327. Los metadatos casi no informan de la disciplina. Con ellos, la accuracy queda por debajo del baseline, probablemente porque la ponderación empuja hacia las clases pequeñas; aun así, su macro-F1 supera al del baseline. El modelo de texto no es el del proyecto (0,412 en validation), sino un SGD sin ajustar.

**Número de publicaciones.** Ridge sobre `log1p(publicaciones)`:

| Entrada | MAE validation | MAE test |
|---|---:|---:|
| Coste, financiación y duración | 6,84 | — |
| Lo anterior + resumen | 6,60 | 6,25 |

Falta un baseline trivial para saber si un MAE de ~6,6 es bueno, y un identificador de publicaciones vacío se interpreta como cero publicaciones.

**¿Ayuda la jerarquía?** Naive Bayes multinomial sobre TF-IDF, plano (39 clases) o jerárquico (primero el nivel 1 y después un modelo por rama):

| Enfoque | Macro-F1 validation | Macro-F1 test |
|---|---:|---:|
| Plano | 0,158 | — |
| Jerárquico | 0,175 | 0,189 |

El clasificador base es mucho más débil que los del proyecto y la comparación no lleva intervalos, así que no permite afirmar que la jerarquía ayude a los modelos buenos.

**Otro encoder.** BERT-Tiny congelado con el mismo procedimiento que MiniLM queda último (0,235 en test frente a 0,321; tablas de §2 y §4.2). Es un encoder mucho más pequeño (2 capas y 128 dimensiones frente a 6 y 384) y con otro preentrenamiento, así que la comparación no aísla una causa. SciBERT, que sería la comparación de dominio interesante, no se ejecutó.

Las extensiones de clasificación multietiqueta y con modelos de lenguaje (zero-shot y few-shot) no se realizaron.

## 6. Conclusiones

1. **La mejor configuración depende del nivel.** En nivel 2, TF-IDF + LinearSVC (0,406) y el fine-tuning de MiniLM (0,391) no se distinguen; por validation la mejor es la ruta C, aunque su cifra es optimista. En nivel 1, el fine-tuning gana con claridad (0,666 frente a 0,633, significativo tras Holm).
2. **Adaptar el encoder aporta más que cambiar el clasificador.** El mismo MiniLM mejora 0,07–0,10 al pasar de congelado a ajustado en nivel 2, y 0,08 en nivel 1. Sin ajuste, los embeddings contextuales no alcanzan a TF-IDF.
3. **Las MLP sobre vectores congelados no mejoran a un clasificador lineal**, salvo ligeramente con Word2Vec (+0,028). Tienen más accuracy pero menos macro-F1 porque dejan de predecir clases, y la ponderación de clases no lo corrigió.
4. **TF-IDF + LinearSVC es muy competitivo para el nivel 2**: se entrena en minutos en CPU y es interpretable, mientras que el fine-tuning necesitó GPU y 25 runs de búsqueda. Para el nivel 1, el fine-tuning compensa.
5. **Gran parte del error restante es ambigüedad de la etiqueta.** Casi la mitad de los fallos de los mejores modelos son otra categoría válida del proyecto, y el clustering sin etiquetas mezcla las mismas clases. Un planteamiento multietiqueta sería más fiel al problema.

## 7. Limitaciones

- La mayoría de los modelos usa una sola semilla y las búsquedas de hiperparámetros son desiguales: la ruta C eligió el máximo de 25 runs y pasa de 0,424 en validation a 0,391 en test.
- El bootstrap mide la incertidumbre del test, no la del entrenamiento.
- El batch de la ruta B se eligió por la loss y no por macro-F1, y es la causa más probable de que quede por debajo de LinearSVC con MiniLM.
- El modelo de nivel 1 de la ruta C reutiliza los hiperparámetros de nivel 2, sin búsqueda propia.
- La regla de la primera categoría elige una entre varias correctas en dos de cada tres proyectos, y hay clases con 1–9 ejemplos en test.
- Los códigos EuroSciVoc se asignan en parte de forma automática a partir del texto, lo que puede favorecer a representaciones léxicas como TF-IDF; no lo hemos podido cuantificar.
- Las curvas de nivel 2 de las rutas A y B proceden de un reentrenamiento con la misma configuración y semilla.
- El cuaderno de preparación de datos usa una ruta fija de Google Drive que hay que ajustar, y el código de representaciones importa un paquete con un nombre que no existe tal cual (se ejecuta con un enlace simbólico).

## 8. Reproducción

```bash
pip install -r requirements.txt
```

Los datos originales (`projects.xlsx` y `SciVocCodes.xlsx`) no se incluyen y deben descargarse desde el enlace del enunciado. El orden de ejecución sigue las partes: preparación de datos y partición, representaciones y LinearSVC (MiniLM tarda unas 4 horas en CPU), redes neuronales (la ruta C necesita GPU) y, por último, los cuadernos de evaluación y de la extensión, que funcionan con los resultados ya guardados en menos de un minuto y no necesitan los resúmenes.

## 9. Autoría y créditos

| Integrante | Contribución |
|---|---|
| Andrea Medrano Romera | Carga y control de calidad de los datos, jerarquía y etiquetado, partición, análisis exploratorio, baseline y extensiones sobre metadatos, publicaciones y clasificación jerárquica |
| Daniel Fernández Alonso | Preprocesado del texto, representaciones TF-IDF, Word2Vec y embeddings contextuales, clasificación con LinearSVC, comparación con BERT-Tiny y clustering de los embeddings contextuales para la extensión |
| Jesús Lapastora Núñez | Redes neuronales en PyTorch (rutas A y B), fine-tuning de MiniLM (ruta C), búsquedas de hiperparámetros multisemilla y Taguchi, modelos de nivel 1 e inferencia |
| Alejandro Tolosa Cabrero | Evaluación conjunta de todos los modelos, nivel 1 de los modelos lineales, bootstrap pareado con corrección de Holm, análisis de errores sobre la taxonomía, análisis de discrepancias de la extensión e integración del informe |

**Material externo.** Datos de CORDIS H2020 y taxonomía EuroSciVoc proporcionados en el enunciado; modelos preentrenados [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) y [`google/bert_uncased_L-2_H-128_A-2`](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2); librerías pandas, NumPy, SciPy, scikit-learn, NLTK, gensim, PyTorch, Hugging Face Transformers, matplotlib y wordcloud.

**Herramientas de IA.** En la parte de representaciones se usó ChatGPT (OpenAI) como apoyo para generar y revisar partes del código, aclarar errores y documentar. En la de redes neuronales se usó el agente de código Codex (OpenAI), y en la de evaluación, Claude (Anthropic), como apoyo para escribir código y redactar. Las cifras proceden de la ejecución del código, y las decisiones metodológicas son del equipo.
