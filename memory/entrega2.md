# Análisis automático de la cobertura mediática de marcas mediante reconocimiento de entidades y clasificación de sentimiento en noticias digitales

**Irusta, Milagros**  
Taller de Tesis I --- Entrega II --- 2026

# Motivación y objetivos

El análisis automático de la cobertura mediática de organizaciones en
noticias financieras es un problema de creciente relevancia tanto en el
ámbito académico del Procesamiento de Lenguaje Natural (NLP) aplicado a
finanzas, como en la práctica del análisis de medios en contextos de
negocio. Comprender cómo son percibidas las organizaciones en los medios
digitales tiene implicancias directas en la toma de decisiones
estratégicas. Este trabajo propone construir un sistema de NLP que
combine reconocimiento de entidades nombradas y clasificación de
sentimiento sobre un corpus de noticias de libre acceso, con foco en el
dominio financiero.

La relevancia científica de esta propuesta radica en la combinación de
dos técnicas complementarias para un caso de uso concreto y de alto
impacto en la industria. El reconocimiento de entidades permite
identificar automáticamente qué organizaciones son mencionadas en el
texto (Nasar et al., 2024), mientras que el análisis de sentimiento,
potenciado por modelos de lenguaje preentrenados, permite clasificar el
tono asociado a cada mención (Vorakitphan et al., 2024).

El aporte concreto de este trabajo reside en la evaluación comparativa
de dos enfoques de clasificación de sentimiento (un modelo neuronal
basado en transformers y un modelo basado en reglas léxicas) sobre un
conjunto de noticias anotado manualmente. Esto permite medir la calidad
de las inferencias producidas y no solo documentar la implementación del
sistema.

El **objetivo general** del trabajo es construir y evaluar un sistema
automático de análisis de cobertura mediática de marcas a partir de un
corpus de noticias de libre acceso. Los **objetivos específicos** son:

- Identificar automáticamente menciones de organizaciones en noticias de
  la categoría *Business* del dataset AG News.

- Clasificar el tono mediático asociado a cada mención como positivo,
  negativo o neutro.

- Comparar el desempeño de tres enfoques de análisis de sentimiento:
  RoBERTa (modelo genérico), FinBERT (modelo especializado en dominio
  financiero), y un sistema híbrido FinBERT + agente LLM que delega al
  agente los casos en que FinBERT no alcanza un umbral de confianza
  predefinido, evaluando si la incorporación de razonamiento contextual
  mejora la clasificación en casos ambiguos.

- Detectar y filtrar contenido patrocinado (publinotas) para reducir el
  sesgo en el análisis de percepción de marcas.

Desde una perspectiva personal, este proyecto articula el interés en el
área de marketing, publicidad y análisis de negocio con herramientas de
NLP aplicado a finanzas, apuntando a construir una solución transparente
y reproducible que pueda servir de base para desarrollos más amplios en
inteligencia de medios y análisis de cobertura financiera.

# Pregunta de investigación

- ¿En qué medida un modelo especializado en dominio financiero (FinBERT)
  supera a un modelo de propósito general (RoBERTa) para clasificar el
  sentimiento en noticias de negocios, y puede un sistema híbrido que
  incorpora un agente LLM como mecanismo de fallback para casos de baja
  confianza mejorar adicionalmente esos resultados?

La pregunta es de carácter **comparativo-evaluativo**: no se busca una
respuesta dicotómica sino cuantificar en qué grado la especialización en
dominio financiero aporta mejoras concretas y medibles sobre un modelo
genérico, utilizando un conjunto de referencia anotado manualmente como
criterio de evaluación (Luo et al., 2024; Vorakitphan et al., 2024).

# Marco teórico

A continuación se presentan las tres referencias centrales que enmarcan
teóricamente este trabajo, junto con su aporte específico al proyecto.

**Nasar et al., 2024** realizan una revisión exhaustiva del estado del
arte en reconocimiento de entidades nombradas, comparando enfoques
tradicionales (basados en características lingüísticas y modelos de
Markov ocultos) con modelos modernos basados en transformers. Su aporte
al presente proyecto es doble: por un lado, justifica la elección del
modelo `dslim/bert-base-NER` como herramienta de extracción, al
demostrar la superioridad de los modelos preentrenados en tareas de NER
sobre texto periodístico. Por otro lado, provee el marco conceptual para
interpretar los resultados de la evaluación del NER en términos de
precisión y exhaustividad.

**Vorakitphan et al., 2024** proponen un enfoque de comprensión profunda
de contenido que combina extracción de entidades con análisis de
sentimiento orientado a aspectos sobre modelos fundacionales. Su trabajo
es el antecedente directo más cercano a la arquitectura propuesta en
esta investigación: muestra que la combinación de ambas técnicas a nivel
de oración (y no de documento) permite obtener inferencias más precisas
sobre la percepción de entidades específicas. Este resultado respalda la
decisión metodológica central del presente trabajo.

**Luo et al., 2024** presentan una revisión sistemática de las técnicas
de análisis de sentimiento basado en aspectos, cubriendo dominios,
métodos y tendencias recientes. Su aporte concreto es la fundamentación
de la decisión de analizar el sentimiento a nivel de oración en lugar
del documento completo, señalando que el análisis a nivel de documento
diluye el tono asociado a entidades específicas cuando una noticia
menciona múltiples organizaciones con valoraciones distintas. Además, la
revisión fundamenta la elección de RoBERTa como modelo de referencia
genérico para la tarea de clasificación de sentimiento a nivel de
oración.

# Conjunto de datos

Se utilizará el **AG News Dataset** (Zhang et al., 2015), un corpus de
libre acceso compuesto por aproximadamente 120.000 noticias en inglés
distribuidas en cuatro categorías: *World*, *Sports*, *Business* y
*Sci/Tech*. El análisis se restringirá a la categoría *Business*, por
dos razones complementarias: la densidad de menciones de organizaciones
comerciales es significativamente mayor en esa categoría, y el modelo de
comparación (FinBERT) fue entrenado específicamente sobre texto
financiero y de negocios, lo que garantiza una evaluación en dominio
consistente. El dataset es público, ampliamente utilizado como benchmark
en tareas de clasificación de texto, y su estructura (título más
descripción por artículo) lo hace adecuado para tareas de extracción de
entidades y análisis de sentimiento a nivel de oración.

Para la evaluación del sistema, se construirá un conjunto de referencia
(*gold standard*) mediante la anotación manual de aproximadamente 100
noticias de la categoría *Business* extraídas del mismo corpus. Cada
mención de organización identificada será etiquetada con su tono
percibido (positivo, negativo o neutro) por la investigadora, lo que
permitirá calcular métricas de calidad como precisión, exhaustividad y
puntuación F1 sobre los resultados de cada modelo.

Cabe señalar como limitación que el corpus puede contener publinotas, es
decir, contenido de apariencia periodística pero de origen publicitario,
cuyo sentimiento artificialmente positivo hacia una marca podría sesgar
el análisis. Esta limitación se aborda mediante un filtro heurístico
descrito en la sección de metodología.

Una limitación adicional a considerar es la posibilidad de solapamiento
entre el corpus de evaluación y los datos de entrenamiento de FinBERT.
El dataset AG News corresponde al período 2004-2005, y Financial
PhraseBank, sobre el cual fue entrenado FinBERT, también utiliza
noticias financieras de esa época. Si existiera solapamiento, el
rendimiento de FinBERT podría estar artificialmente inflado en la
evaluación. Esta limitación queda declarada explícitamente y será
considerada al interpretar los resultados comparativos.

# Metodología

## Técnicas

El trabajo se organizará en cuatro etapas:

**1. Carga y análisis exploratorio de datos (EDA).** Se realizará una
exploración del corpus AG News restringido a la categoría *Business*,
incluyendo distribución de longitudes, vocabulario más frecuente,
fuentes dominantes y detección de publinotas. Esta etapa permite validar
la calidad del corpus y orientar las decisiones de preprocesamiento.

**2. Reconocimiento de entidades nombradas.** Se utilizará el modelo
preentrenado `dslim/bert-base-NER` (Nasar et al., 2024), entrenado sobre
el corpus CoNLL-2003 (Tjong Kim Sang & De Meulder, 2003), para
identificar automáticamente menciones de organizaciones (`ORG`) en cada
noticia. El modelo se aplica sobre el texto original para preservar las
señales lingüísticas que requiere para la detección de entidades
(mayúsculas, puntuación, entre otras).

**3. Análisis de sentimiento y comparación de modelos.** Para cada
oración donde se detecte una mención de organización, se aplicarán y
compararán tres enfoques de clasificación de sentimiento (Vorakitphan et
al., 2024; Luo et al., 2024):

*Sistema 1 — RoBERTa:* modelo de propósito general
(`cardiffnlp/twitter-roberta-base-sentiment-latest`), entrenado sobre
Twitter, utilizado como línea de base.

*Sistema 2 — FinBERT:* modelo especializado (Araci, 2019)
(`ProsusAI/finbert`), entrenado sobre Financial PhraseBank. Permite
evaluar si la especialización en dominio financiero aporta mejoras
concretas sobre el modelo genérico.

*Sistema 3 — FinBERT + agente LLM (fallback):* sistema híbrido en el que
FinBERT clasifica directamente cuando el score de confianza supera un
umbral predefinido (por ejemplo, 0.80), y delega al agente LLM los casos
de baja confianza. El agente recibe la oración y la entidad detectada, y
produce una clasificación de sentimiento junto con un razonamiento
explícito. Este diseño apunta a combinar la eficiencia de un modelo
especializado con la capacidad de razonamiento contextual de un modelo
de lenguaje grande, cubriendo los casos ambiguos que los clasificadores
tradicionales manejan con menor precisión (negaciones, ironía, contexto
financiero técnico).

La comparación de los tres sistemas se realizará sobre el conjunto de
referencia anotado manualmente, evaluando Macro-F1 para cada modelo. El
análisis se realiza a nivel de oración (y no de documento completo) para
capturar el contexto inmediato de cada mención.

**4. Visualización de datos y resultados.** El resultado final será una
tabla de organizaciones con su frecuencia de mención y distribución de
sentimiento, complementada con visualizaciones de distribución y
tendencias que permitan interpretar la percepción mediática de cada
marca.

# Análisis exploratorio de datos

## Descripción general del corpus

El corpus de trabajo está compuesto por 30.000 noticias correspondientes
a la categoría *Business* del conjunto de entrenamiento de AG News. El
conjunto de prueba cuenta con 1.900 noticias de la misma categoría. La
restricción a una única categoría responde a dos criterios: la alta
densidad de menciones de organizaciones comerciales en noticias de
negocios, y la consistencia de dominio con FinBERT, el modelo de
comparación utilizado en la evaluación.

![Distribución de categorías en los conjuntos de entrenamiento (120.000 noticias) y prueba (7.600 noticias) del dataset AG News. El corpus está perfectamente balanceado: 30.000 noticias por clase en entrenamiento y 1.900 en prueba.](fig_class_distribution.png)

*Figura (fig:class_dist): Distribución de categorías en los conjuntos de entrenamiento (120.000 noticias) y prueba (7.600 noticias) del dataset AG News. El corpus está perfectamente balanceado: 30.000 noticias por clase en entrenamiento y 1.900 en prueba.*

## Calidad de los datos

El dataset no presenta valores nulos ni filas duplicadas en ninguna de
sus columnas. Las columnas *Title* y *Description* son cadenas de texto
en formato UTF-8, listas para procesar. La ausencia de valores faltantes
simplifica el preprocesamiento y elimina la necesidad de imputación.

## Longitud de los textos

La longitud mediana de los textos procesados (título más descripción
concatenados) es de 39 palabras, con una media de 38,5 y una desviación
estándar de 8,2 palabras. Ninguna noticia supera las 350 palabras, lo
que implica que el 0% del corpus excede el límite de 512 tokens de BERT.
Este resultado es metodológicamente relevante: confirma que el
truncamiento aplicado por FinBERT y RoBERTa no descarta información
relevante en ninguna noticia del corpus.

![Distribución de palabras (izquierda) y caracteres (derecha) por noticia en la categoría *Business*. La línea roja indica la mediana (39 palabras / 232 caracteres). Ninguna noticia supera el límite de 512 tokens de BERT, por lo que el truncamiento es irrelevante para este corpus.](fig_text_length.png)

*Figura (fig:text_length): Distribución de palabras (izquierda) y caracteres (derecha) por noticia en la categoría *Business*. La línea roja indica la mediana (39 palabras / 232 caracteres). Ninguna noticia supera el límite de 512 tokens de BERT, por lo que el truncamiento es irrelevante para este corpus.*

## Detección y filtrado de publinotas

Las publinotas son contenido patrocinado que adopta el formato de una
nota periodística. Si no se filtran, el sentimiento detectado hacia las
marcas mencionadas puede quedar sesgado hacia valores positivos
artificialmente. Se implementó un filtro heurístico basado en
expresiones regulares que detecta términos indicadores de comunicados de
prensa y wire services: *press release*, *sponsored*, *PRNewswire*,
*BusinessWire* y *Globe Newswire*, entre otros.

El patrón *advertising/advertisement* fue evaluado pero excluido del
filtro final, ya que generó 204 falsos positivos en la categoría
*Business*: artículos legítimos sobre la industria publicitaria que
contienen esas palabras en contexto editorial y no como indicadores de
contenido patrocinado. Esta decisión implica que el filtro es
conservador por diseño: puede no detectar todas las publinotas
existentes, pero minimiza la pérdida de noticias válidas.

Aplicado el filtro, se detectaron 69 publinotas (0,23% del corpus de
trabajo). El corpus final queda compuesto por 29.931 noticias.

![Composición del corpus *Business* tras el filtrado (izquierda) y patrones disparadores del filtro de publinotas (derecha). Se detectaron 69 publinotas (0,23%), principalmente mediante los patrones *sponsored*, *prnewswire* y *business wire*.](fig_sponsored.png)

*Figura (fig:sponsored): Composición del corpus *Business* tras el filtrado (izquierda) y patrones disparadores del filtro de publinotas (derecha). Se detectaron 69 publinotas (0,23%), principalmente mediante los patrones *sponsored*, *prnewswire* y *business wire*.*

### Validación empírica del filtro

Para justificar el filtro más allá de la intuición, se corrió FinBERT
sobre las 69 publinotas detectadas y sobre una muestra equivalente de 69
noticias regulares, comparando las distribuciones de sentimiento
resultantes.

Los resultados muestran que las publinotas presentan 24,6% de
sentimiento positivo, 47,8% neutro y 27,5% negativo; mientras que las
noticias regulares muestran 31,9% positivo, 24,6% neutro y 43,5%
negativo. La diferencia en sentimiento positivo es de $-7,3$ puntos
porcentuales (publinotas $-$ regulares) y de $-16,0$ puntos porcentuales
en sentimiento negativo.

Este resultado es contraintuitivo: las publinotas detectadas no muestran
un sesgo positivo respecto a las noticias regulares en esta muestra. Una
posible explicación es que el filtro conservador captura principalmente
comunicados institucionales (PRNewswire, BusinessWire) cuyo tono no es
necesariamente elogioso, mientras que las publinotas de tono más
favorable pueden estar enmascaradas como noticias ordinarias y, por
tanto, no detectadas. El filtro se mantiene como medida preventiva,
declarando explícitamente esta limitación.

![Distribución de sentimiento según FinBERT para las 69 publinotas detectadas versus una muestra equivalente de noticias regulares. Las publinotas muestran mayor proporción de sentimiento neutro (48%) y menor proporción de sentimiento negativo (28%) respecto a las noticias regulares (25% neutro, 44% negativo).](fig_sponsored_sentiment.png)

*Figura (fig:sponsored_sentiment): Distribución de sentimiento según FinBERT para las 69 publinotas detectadas versus una muestra equivalente de noticias regulares. Las publinotas muestran mayor proporción de sentimiento neutro (48%) y menor proporción de sentimiento negativo (28%) respecto a las noticias regulares (25% neutro, 44% negativo).*

## Fuentes de las noticias

El 92% de las noticias no presenta una fuente identificable en el
título. Entre las fuentes identificables, Reuters (1.260 noticias)
concentra la mayor parte, seguido de AP (221), AFP (193) y Forbes.com
(69). Cabe señalar que las entradas *Update1*, *Update2*, etc. son
versiones sucesivas de una misma noticia (actualizaciones de wire
services), no fuentes independientes. La dominancia de agencias
angloamericanas constituye una limitación del corpus: la cobertura puede
estar sesgada hacia grandes corporaciones con presencia en los mercados
financieros estadounidenses.

## Resumen del corpus final

La tabla de abajo sintetiza las características
principales del corpus de trabajo tras el filtrado de publinotas.

| **Aspecto**                       | **Resultado**           |
|:----------------------------------|:------------------------|
| Tamaño del corpus (entrenamiento) | 29.931 noticias         |
| Categoría incluida                | Business                |
| Categoría única                   | Sin problema de balance |
| Valores nulos                     | 0                       |
| Filas duplicadas                  | 0                       |
| Longitud mediana por noticia      | 39 palabras             |
| Noticias sobre límite de BERT     | 0%                      |
| Publinotas detectadas y filtradas | 69 (0.23%)              |

Resumen del corpus de trabajo tras el filtrado de publinotas.

**Conclusión del EDA:** El dataset presenta alta calidad estructural. El
principal riesgo de sesgo identificado son las publinotas, cuyo volumen
es bajo pero cuyo impacto sobre el análisis de sentimiento de marca
puede ser desproporcionado si se concentran en organizaciones
específicas. El filtro implementado es conservador por diseño, y esta
limitación se declarará explícitamente en el análisis de resultados.

# Referencias

Nasar, Z., Jaffry, S. W., y Malik, M. K. (2024). *Recent Advances in
Named Entity Recognition: A Comprehensive Survey and Comparative Study*.
arXiv:2401.10825 \[cs.CL\]. Recuperado de
<https://arxiv.org/abs/2401.10825>

Vorakitphan, V., Valentino, M., y Freitas, A. (2024). *Deep Content
Understanding Toward Entity and Aspect Target Sentiment Analysis on
Foundation Models*. arXiv:2407.04050 \[cs.CL\]. Recuperado de
<https://arxiv.org/abs/2407.04050>

Luo, L., et al. (2024). *A Systematic Review of Aspect-based Sentiment
Analysis: Domains, Methods, and Trends*. arXiv:2311.10777 \[cs.CL\].
Publicado en *Artificial Intelligence Review*, Springer.
<https://arxiv.org/abs/2311.10777>

Araci, D. (2019). *FinBERT: Financial Sentiment Analysis with
Pre-trained Language Models*. arXiv:1908.10063 \[cs.CL\]. Recuperado de
<https://arxiv.org/abs/1908.10063>

Tjong Kim Sang, E. F., y De Meulder, F. (2003). *Introduction to the
CoNLL-2003 Shared Task: Language-Independent Named Entity Recognition*.
En *Proceedings of the 7th Conference on Natural Language Learning
(CoNLL-2003)*, pp. 142–147. Edmonton, Canadá: Association for
Computational Linguistics. <https://aclanthology.org/W03-0419>

Zhang, X., Zhao, J., y LeCun, Y. (2015). *Character-level Convolutional
Networks for Text Classification*. En *Advances in Neural Information
Processing Systems (NeurIPS)*, vol. 28, pp. 649–657. Curran Associates.
<https://arxiv.org/abs/1509.01626>

