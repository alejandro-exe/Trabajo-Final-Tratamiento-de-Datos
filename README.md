# Clasificación temática de proyectos H2020 en la taxonomía EuroSciVoc

Andrea Medrano Romera · Daniel Fernández Alonso · Jesús Lapastora Núñez · Alejandro Tolosa Cabrero

Trabajo final de Tratamiento de Datos. El objetivo es predecir, a partir del resumen de un proyecto H2020 (CORDIS), su disciplina científica en la taxonomía EuroSciVoc. La tarea principal es el nivel 2 (39 clases); el nivel 1 (6 clases) sirve como comparación. Se comparan tres representaciones del texto (TF-IDF, Word2Vec y embeddings de MiniLM) con un clasificador lineal, redes neuronales en PyTorch y el ajuste fino de un Transformer. La evaluación usa macro-F1 sobre un conjunto de test que no interviene en ninguna decisión.

## 1. Datos y etiquetas

El conjunto de partida tiene 35 378 proyectos. Cada uno trae uno o varios códigos EuroSciVoc; su etiqueta es la primera de sus categorías que llega al nivel 2, y su rama de nivel 1 se obtiene de la jerarquía. Se descartan 3 326 proyectos sin códigos y 70 sin ningún código de nivel 2, de modo que quedan **31 982 proyectos (90,40 %)**. La cifra orientativa del enunciado (90,31 %) corresponde a mirar solo el primer código; la diferencia son 31 proyectos cuyo primer código es demasiado general pero que tienen otro posterior válido.

Dos rasgos de los datos condicionan todo el trabajo:

- **Desbalance.** La clase mayor (*biological sciences*) tiene 3 464 proyectos y la menor (*other medical sciences*), 9: una razón de 385. Seis clases tienen 9 proyectos o menos en test.
- **Proyectos multietiqueta.** El 67,8 % de los proyectos tiene más de una categoría de nivel 2 válida, aunque solo se usa la primera.

La partición es única para todo el trabajo: 70/15/15, estratificada por la etiqueta de nivel 2 y con semilla 42 (22 387 / 4 797 / 4 798 proyectos). El baseline que predice siempre la clase mayoritaria obtiene en test una accuracy de 0,108 y un macro-F1 de 0,005 (nivel 1: 0,392 y 0,094).

Del análisis exploratorio: los resúmenes tienen 265 palabras de media; los proyectos empiezan entre 2014 y 2023, con unos 4 500 por año entre 2015 y 2019; y los países coordinadores más frecuentes son Reino Unido, España, Alemania, Francia e Italia.

## 2. Representaciones y clasificador lineal

Todo lo que se aprende del corpus (vocabulario, IDF, Word2Vec y escaladores) se ajusta solo con train.

| Representación | Decisiones principales |
|---|---|
| TF-IDF | Minúsculas, sin stopwords, stemming Snowball; unigramas y bigramas con `min_df=5` y `max_df=0.8`; 119 739 términos |
| Word2Vec | Skip-gram de 100 dimensiones entrenado con train; media de las palabras conocidas y escalado; 3,0 % de tokens OOV en validation |
| MiniLM congelado | `all-MiniLM-L6-v2` sobre el texto original; media de la última capa (384 dimensiones); 512 tokens, solo 28 resúmenes se truncan |

Sobre cada representación se entrena un LinearSVC con `class_weight="balanced"`, eligiendo C ∈ {0,1; 1; 10} con el macro-F1 de validation.

| Representación | Macro-F1 validation | Macro-F1 test | Accuracy test |
|---|---:|---:|---:|
| TF-IDF | **0,412** | **0,406** | **0,546** |
| MiniLM congelado | 0,325 | 0,321 | 0,427 |
| Word2Vec | 0,276 | 0,278 | 0,385 |

TF-IDF gana con claridad. En resúmenes técnicos, los términos de dominio muy específicos discriminan mucho y un modelo lineal los aprovecha bien; Word2Vec pierde el orden al promediar y MiniLM aporta contexto, pero no está adaptado a la tarea.

## 3. Redes neuronales

Se siguieron tres rutas, todas con selección por macro-F1 de validation, guardando la mejor época y evaluando test una sola vez:

- **Ruta A:** MLP sobre Word2Vec (100 → 128 → 39). Se muestrearon 20 configuraciones y las tres finalistas se repitieron con cinco semillas; sus diferencias (≈ 0,003) quedaron dentro de la variación entre semillas.
- **Ruta B:** MLP sobre MiniLM congelado (una capa de 256), con búsqueda multisemilla del tamaño de la red.
- **Ruta C:** fine-tuning de MiniLM con Hugging Face. Se exploraron tasa de aprendizaje, batch, épocas y weight decay con tres diseños Taguchi L9 (25 runs). Ganó lr 5e-5, batch 8, weight decay 0,1 y 10 épocas, con la mejor época en la 8. El modelo de nivel 1 usa la misma configuración.

| Ruta | Macro-F1 validation N2 | Macro-F1 test N2 | Macro-F1 test N1 |
|---|---:|---:|---:|
| A · MLP sobre Word2Vec | 0,296 | 0,306 | 0,592 |
| B · MLP sobre MiniLM | 0,288 | 0,296 | 0,588 |
| C · fine-tuning de MiniLM | **0,424** | **0,391** | **0,666** |

![Curvas de aprendizaje](<Alejandro (parte 4)/resultados/figuras/curvas_aprendizaje_finales.png>)

En las rutas A y B, train y validation avanzan juntas: no hay sobreajuste y el límite lo pone la representación. En la ruta C, la loss de validation sube desde la época 3–4 mientras el macro-F1 sigue mejorando hasta la 8; como la métrica del proyecto es macro-F1, se selecciona por ella y no por la loss.

En la ruta B se fijó un batch de 512 porque mejoraba la loss, aunque en validation un batch de 128 daba más macro-F1 (0,322 frente a 0,287). No se cambió después de ver test y se recoge como limitación.

![Búsquedas de la ruta C y efecto del batch en la ruta B](<Alejandro (parte 4)/resultados/figuras/curvas_busquedas_c_y_batch_b.png>)

## 4. Evaluación

Todos los modelos se comparan sobre los mismos 4 798 proyectos de test. La métrica principal es macro-F1, porque da el mismo peso a las 39 clases; con este desbalance, la accuracy premiaría ignorar las clases pequeñas. La incertidumbre se mide con un bootstrap pareado (2 000 réplicas del test, las mismas para todos los modelos) y las comparaciones se corrigen por Holm (21 pares por nivel). Con este test, diferencias de macro-F1 menores de unas tres centésimas no son interpretables. La mejor configuración se elige por validation, nunca por test.

| Modelo | Macro-F1 N2 [IC 95 %] | Accuracy N2 | Macro-F1 N1 [IC 95 %] | Accuracy N1 |
|---|---|---:|---|---:|
| LinearSVC · TF-IDF | **0,406** [0,378–0,436] | 0,546 | 0,633 [0,614–0,651] | 0,676 |
| Fine-tuning · MiniLM (ruta C) | 0,391 [0,367–0,418] | **0,550** | **0,666** [0,647–0,684] | **0,716** |
| LinearSVC · MiniLM congelado | 0,321 [0,306–0,335] | 0,427 | 0,584 [0,567–0,602] | 0,632 |
| MLP · Word2Vec (ruta A) | 0,306 [0,289–0,327] | 0,482 | 0,592 [0,570–0,612] | 0,666 |
| MLP · MiniLM congelado (ruta B) | 0,296 [0,281–0,316] | 0,483 | 0,588 [0,566–0,608] | 0,652 |
| LinearSVC · Word2Vec | 0,278 [0,264–0,289] | 0,385 | 0,582 [0,564–0,598] | 0,626 |
| Baseline mayoritaria | 0,005 | 0,108 | 0,094 | 0,392 |

| | |
|---|---|
| ![Macro-F1 por nivel](<Alejandro (parte 4)/resultados/figuras/macro_f1_niveles.png>) | ![Intervalos bootstrap](<Alejandro (parte 4)/resultados/figuras/bootstrap_ic_macro_f1.png>) |

**Mejor configuración.** Por validation, la ruta C (0,424 frente a 0,412 de TF-IDF), aunque esa cifra es optimista: es el máximo de 25 runs con una sola semilla y en test baja a 0,391.

**Diferencias principales** (todas significativas tras Holm salvo la primera):

| Comparación | Nivel | Diferencia | IC 95 % |
|---|---|---:|---|
| TF-IDF − ruta C | 2 | +0,015 | [−0,010; 0,042] · no distinguibles |
| Ruta C − LinearSVC · MiniLM congelado | 2 | +0,070 | [0,045; 0,101] |
| Ruta C − MLP · MiniLM congelado | 2 | +0,096 | [0,067; 0,120] |
| Ruta C − TF-IDF | 1 | +0,033 | [0,017; 0,049] |

**¿Cambia el ranking entre niveles?** Sí, en la cabeza. En nivel 2, TF-IDF y el fine-tuning no se distinguen; en nivel 1, el fine-tuning gana con ventaja significativa y en las seis clases. Por debajo, las representaciones congeladas se igualan en nivel 1: la ventaja de MiniLM sobre Word2Vec con LinearSVC pasa de +0,044 (significativa) a +0,002. Una explicación plausible es el tamaño de las clases: en nivel 2, la ruta C gana en las clases grandes y pierde en las medianas y pequeñas, que en nivel 1 desaparecen.

**Congelado frente a ajustado.** Con el mismo encoder y el mismo texto, ajustar MiniLM a la tarea mejora entre 0,07 y 0,10 de macro-F1. Es la comparación más limpia del trabajo. Las MLP sobre vectores congelados, en cambio, no mejoran a un clasificador lineal: tienen más accuracy pero menos macro-F1 y dejan de predecir entre 6 y 9 clases.

### Errores y taxonomía

| | |
|---|---|
| ![Matriz de confusión de la ruta C](<Alejandro (parte 4)/resultados/figuras/cm_n2_Fine-tuning_MiniLM_ajustado.png>) | ![Matriz de confusión de TF-IDF](<Alejandro (parte 4)/resultados/figuras/cm_n2_LinearSVC_TF-IDF.png>) |

En las matrices, las clases se agrupan por su rama de nivel 1 y los recuadros marcan clases hermanas.

| Modelo | Errores entre hermanas (azar) | Errores que son otra categoría del proyecto | Accuracy oficial | Accuracy aceptando cualquier categoría |
|---|---|---:|---:|---:|
| Fine-tuning · MiniLM | 34 % (21 %) | 47 % | 0,550 | 0,761 |
| LinearSVC · TF-IDF | 33 % (21 %) | 52 % | 0,546 | 0,782 |
| Baseline mayoritaria | 32 % (32 %) | 12 % | 0,108 | 0,213 |

Un tercio de los errores cae entre clases hermanas, frente a un 21 % esperable al azar; el resto cruza de rama, sobre todo entre medicina y biología y entre informática, ingeniería eléctrica y física. Más revelador: casi la mitad de los errores de los dos mejores modelos predicen una categoría que el proyecto sí tiene asignada, frente al 12 % del baseline. Buena parte del error no es del modelo, sino de la etiqueta única. La accuracy que acepta cualquier categoría es solo una cota superior.

![Errores y taxonomía](<Alejandro (parte 4)/resultados/figuras/errores_taxonomia.png>)

## 5. Extensión: clustering frente a la taxonomía

Se agruparon los embeddings de MiniLM con k-means (k = 39, sin etiquetas, ajustado con train) y se compararon los grupos de validation con EuroSciVoc. El acuerdo es bajo (ARI 0,093, NMI 0,301), aunque muy por encima del azar (ARI ≤ 0,001 con los grupos permutados). Las clases generalistas, como *computer and information sciences* o *biological sciences*, necesitan 11–13 grupos para reunir el 80 % de sus proyectos: no son un tema, sino varios. Las humanidades son las más compactas.

En 38 de los 39 grupos, la mezcla de clases se explica en parte por proyectos interdisciplinares: los proyectos minoritarios de cada grupo tienen la clase mayoritaria entre sus categorías con mucha más frecuencia que en el conjunto. Además, los pares de clases que el clustering mezcla son los mismos que confunden los clasificadores (correlación de Spearman entre 0,54 y 0,68 según el modelo). La dificultad está en las propias clases, no solo en un modelo.

![Clustering frente a confusión](<Alejandro (parte 4)/resultados/figuras/ext5_clustering_vs_confusion.png>)

Se exploraron además otras cuatro extensiones, con alcance limitado: el aporte de los metadatos frente al texto (los metadatos casi no informan de la disciplina), la predicción del número de publicaciones, un clasificador jerárquico con Naive Bayes y un encoder más pequeño (BERT-Tiny, que queda último con 0,235). Ninguna se usó para conclusiones principales.

## 6. Conclusiones

1. **La mejor configuración depende del nivel.** En nivel 2, TF-IDF + LinearSVC y el fine-tuning de MiniLM no se distinguen; en nivel 1 gana el fine-tuning (+0,033, significativo).
2. **Adaptar el encoder aporta más que cambiar el clasificador.** El mismo MiniLM mejora 0,07–0,10 al pasar de congelado a ajustado; sin ajuste, los embeddings no alcanzan a TF-IDF.
3. **TF-IDF + LinearSVC es muy competitivo** para el nivel 2: se entrena en minutos en CPU y es interpretable, mientras que el fine-tuning necesitó GPU y 25 runs de búsqueda.
4. **Gran parte del error restante es ambigüedad de la etiqueta.** Casi la mitad de los fallos son otra categoría válida del proyecto, y el clustering sin etiquetas mezcla las mismas clases. Un planteamiento multietiqueta sería más fiel al problema.

## 7. Limitaciones

- Una sola semilla en la mayoría de los modelos y búsquedas de hiperparámetros desiguales; la cifra de validation de la ruta C es optimista.
- El bootstrap mide la incertidumbre del test, no la del entrenamiento.
- El batch de la ruta B se eligió por la loss y no por macro-F1.
- El modelo de nivel 1 de la ruta C no tuvo búsqueda propia.
- La regla de la primera categoría elige una entre varias correctas en dos de cada tres proyectos, y hay clases con 1–9 ejemplos en test.
- Los códigos EuroSciVoc se asignan en parte de forma automática a partir del texto, lo que puede favorecer a TF-IDF.
- Las curvas de nivel 2 de las rutas A y B proceden de un reentrenamiento con la misma configuración y semilla.

## 8. Reproducción

```bash
pip install -r requirements.txt
```

Los datos originales (`projects.xlsx` y `SciVocCodes.xlsx`) no se incluyen y deben descargarse desde el enlace del enunciado. El orden de ejecución sigue las partes: preparación de datos y partición, representaciones y LinearSVC, redes neuronales (la ruta C necesita GPU) y, por último, los cuadernos de evaluación y de la extensión, que funcionan con los resultados ya guardados y no necesitan los resúmenes.

## 9. Autoría y créditos

| Integrante | Contribución |
|---|---|
| Andrea Medrano Romera | Carga y control de calidad de los datos, jerarquía y etiquetado, partición, análisis exploratorio, baseline y extensiones sobre metadatos, publicaciones y clasificación jerárquica |
| Daniel Fernández Alonso | Preprocesado del texto, representaciones TF-IDF, Word2Vec y embeddings contextuales, clasificación con LinearSVC, comparación con BERT-Tiny y clustering de los embeddings contextuales para la extensión |
| Jesús Lapastora Núñez | Redes neuronales en PyTorch (rutas A y B), fine-tuning de MiniLM (ruta C), búsquedas de hiperparámetros, modelos de nivel 1 e inferencia |
| Alejandro Tolosa Cabrero | Evaluación conjunta de todos los modelos, nivel 1 de los modelos lineales, bootstrap pareado, análisis de errores sobre la taxonomía, análisis de discrepancias de la extensión e integración del informe |

**Material externo.** Datos de CORDIS H2020 y taxonomía EuroSciVoc proporcionados en el enunciado; modelos preentrenados [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) y [`google/bert_uncased_L-2_H-128_A-2`](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2); librerías pandas, NumPy, SciPy, scikit-learn, NLTK, gensim, PyTorch, Hugging Face Transformers, matplotlib y wordcloud.

**Herramientas de IA.** En la parte de representaciones se usó ChatGPT (OpenAI) como apoyo para generar y revisar partes del código, aclarar errores y documentar. En la de redes neuronales se usó el agente de código Codex (OpenAI), y en la de evaluación, Claude (Anthropic), como apoyo para escribir código y redactar. Las cifras proceden de la ejecución del código, y las decisiones metodológicas son del equipo.
