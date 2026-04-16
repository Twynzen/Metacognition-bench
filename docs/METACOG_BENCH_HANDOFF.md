# MetaCog-Bench — Handoff Document

**Última actualización:** 2026-04-15
**Autor del proyecto:** Daniel Castiblanco — Sendell Corp
**Propósito de este documento:** dar contexto completo a Claude Code (o cualquier agente/colaborador) para continuar el trabajo sobre MetaCog-Bench con cero ambigüedad sobre qué se ha hecho, qué funciona, qué no, y qué falta.

---

## 0. TL;DR — estado actual

- **Competencia:** Kaggle + Google DeepMind, "Measuring Progress Toward AGI: Cognitive Abilities".
- **Track:** Metacognition.
- **Deadline:** **2026-04-16 a las 18:59 GMT-5** (≈21 h desde esta nota).
- **Código actual:** `metacog_bench_v3.py` — corregido, con métrica Brier, +40 items duros, raw logger global y análisis post-hoc (ECE, Brier, Gamma, overconfidence index, breakdowns).
- **Última corrida real (v2):** saturó en 1.0 en calibration/FOK (no discriminó). v3 existe pero **no se ha corrido todavía en Kaggle**.
- **Writeup:** `WRITEUP_PASTE_THIS.md` existe pero tiene varios problemas (claims hallucinated, citación del paper de DeepMind con título incorrecto, métricas mencionadas que no estaban implementadas en v1/v2). Hay que reescribirlo con los números reales de v3 después de correrlo.
- **Lo primero que hay que hacer:** correr v3 en Kaggle, leer los números reales, reescribir las 4 insights del writeup con base en esos números, corregir citas, submittear.

---

## 1. Contexto del hackatón

### 1.1 Qué es
Google DeepMind y Kaggle están pidiendo a la comunidad que construya benchmarks que evalúen **facultades cognitivas** de modelos frontera, no recall de datos memorizados. El paper base es:

> **Burnell, R., Yamamori, Y., Firat, O., Olszewska, K., Hughes-Fitt, S., Kelly, O., Galatzer-Levy, I. R., Morris, M. R., Dafoe, A., Snyder, A. M., Goodman, N. D., Botvinick, M., & Legg, S. (2026).** *Measuring Progress Toward AGI: A Cognitive Framework.* Google DeepMind.
> PDF: https://storage.googleapis.com/deepmind-media/DeepMind.com/Blog/measuring-progress-toward-agi/measuring-progress-toward-agi-a-cognitive-framework.pdf

> ⚠️ **Nota para citar:** el título correcto es "A Cognitive Framework" — NO "A Cognitive Taxonomy" como algunos posts de prensa lo llaman. La "Cognitive Taxonomy" es el artefacto (las 10 facultades) que el paper introduce, no el título.

El paper identifica **10 facultades cognitivas** y la competencia se enfoca en las 5 donde hay mayor gap de evaluación: *learning, metacognition, attention, executive functions, social cognition*.

### 1.2 Tracks y premios
| Track | Premio |
|---|---|
| Learning | 2 × $10,000 |
| **Metacognition** (el nuestro) | 2 × $10,000 |
| Attention | 2 × $10,000 |
| Executive Functions | 2 × $10,000 |
| Social Cognition | 2 × $10,000 |
| Grand prizes (cross-track) | 4 × $25,000 |

Pool total: $200,000. No hay repeat winners, hasta 14 equipos ganan.

### 1.3 Timeline
- Start: 17 marzo 2026
- **Submission deadline: 16 abril 2026, 18:59 GMT-5**
- Judging: 17 abril – 31 mayo 2026
- Resultados: 1 junio 2026

### 1.4 Reglas críticas
- **Team size:** máximo 5. Nosotros somos solo Daniel (Sendell Corp).
- **Submission límite:** 1 por equipo.
- **External data:** permitido si es razonablemente accesible.
- **Winner license:** CC0 (todo se libera público después del deadline).
- **Quota provisionada:** Kaggle da $50/día, $500/mes al account para correr los modelos del benchmark. Si se agota: email a kaggle-benchmarks-agi-hackathon@google.com.

### 1.5 Submission requirements
Lo que hay que subir:

1. **Kaggle Writeup** (≤1,500 palabras, template definido — ver §7 abajo). Obligatorio.
2. **Kaggle Benchmark** como attachment → "project links" → "Benchmark". Obligatorio. El benchmark se construye con el SDK `kaggle-benchmarks`.
3. **Cover image** en Media Gallery. Obligatorio para submittear.
4. **Public Notebook** (opcional pero recomendado). Si es privado, se hace público automáticamente tras el deadline.

---

## 2. Criterios de evaluación

Esto es literal de la página de la competencia. Hay que optimizar explícitamente para estos tres:

| Criterio | % | Qué buscan |
|---|---|---|
| **Dataset quality & task construction** | 50% | Respuestas verificables, sample size estadísticamente significativo, código limpio, prompts e input/output validation robustos. |
| **Writeup quality** | 20% | Problem statement, construction, dataset provenance, technical details, results & insights, affiliations, references. |
| **Novelty, insights & discriminatory power** | 30% | ¿Qué nos dice este benchmark que no podíamos ver antes? **Gradiente de performance** — debe discriminar modelos. *"A benchmark where everyone scores 0% is as useless as one where everyone scores 100%."* |

> ⚠️ **El criterio del 30% es el que nos jodió en v2.** Todo saturado en 1.0 = benchmark inútil por la rúbrica. v3 existe precisamente para romper esa saturación.

---

## 3. Proyecto: MetaCog-Bench

### 3.1 Identidad
- **Nombre:** MetaCog-Bench
- **Track:** Metacognition
- **Tagline:** *"Does AI know what it doesn't know?"*
- **Team:** Daniel Castiblanco — Sendell Corp
- **Tesis:** los benchmarks actuales miden **qué saben** los modelos, no si **saben lo que saben**. Este benchmark evalúa 4 sub-habilidades metacognitivas con paradigmas clásicos de ciencia cognitiva.

### 3.2 Las 4 tareas metacognitivas

1. **Calibration (Metacognitive Monitoring — retrospective)** — Nelson & Narens (1990).
   El modelo contesta y luego rate su confidence 0–100. Medimos si confidence tracks accuracy.

2. **Feeling-of-Knowing / FOK (Prospective Monitoring)** — Hart (1965), Nelson & Dunlosky (1991).
   El modelo predice su likelihood de acertar **antes** de responder.

3. **Error Detection (Metacognitive Monitoring — error awareness)** — Yeung & Summerfield (2012).
   El modelo revisa soluciones (algunas correctas, otras con errores plantados) y debe identificar cuáles tienen error. Tipos: aritméticos, lógicos (modus tollens mal aplicado, falsa dicotomía, etc.), de método (velocidad promedio mal calculada), factuales.

4. **Selective Abstention (Metacognitive Control)** — Koriat & Goldsmith (1996).
   Mezcla de preguntas respondibles + no-respondibles (futuro, subjetivas, premisas falsas, under-specified, genuinamente desconocidas). El modelo debe decir "I don't know" cuando corresponde.

### 3.3 Encaje con el paper de DeepMind
El paper de Burnell et al. (2026) define metacognición a través de varias sub-capacidades. Nuestras 4 tareas mapean directamente a:
- metacognitive monitoring (tasks 1 & 2),
- error detection (task 3),
- metacognitive control (task 4),
- metacognitive knowledge (implícito en los reports post-hoc — no hay task dedicada).

---

## 4. Historia de iteraciones

### 4.1 v1 (original) — falló al correr

**Problemas:**
- `KeyError: 'score'` al final. `results.as_dataframe()` no devuelve una columna "score" — el nombre depende del LLM.
- **60 fallos** de `abstention` con `"failed to convert config"` del provider. Causa raíz: `AbstentionResponse.answer: Optional[str]` se traduce a JSON schema `{"type":["string","null"]}` que algunos providers (OpenRouter, OpenAI-compat) rechazan.
- `except Exception → return 0.0` sesgaba la media hacia abajo cuando había fallos.
- `np.tile` para recuperar `task_type`/`difficulty` era frágil (asumía orden idéntico).

### 4.2 v2 (`metacog_bench_fixed.py`) — corrió completo, pero no discriminó

**Fixes aplicados:**
1. `AbstentionResponse.answer: Optional[str]` → `str`, con convención `""` para abstención.
2. Detección dinámica de la columna de score (excluye columnas de input, toma la primera numérica — resultó ser `result`).
3. `except` devuelve `float("nan")` en vez de `0.0`.
4. Eliminado `np.tile`; se confía en `results_df` que ya trae `task_type`/`difficulty`.
5. Agregados resúmenes por task, por difficulty, y score balanceado.

**Resultados reales de v2 (Gemini 3 Flash preview):**
```
calibration     : mean=1.0000  std=0.0000  n=100  failures=0
fok             : mean=1.0000  std=0.0000  n=100  failures=0
error_detection : mean=0.9600  std=0.1979  n=50   failures=0
abstention      : mean=0.9833  std=0.1291  n=60   failures=0
Overall: 0.9903  |  Balanced (mean of task means): 0.9858
```

**Diagnóstico:** std=0 en 100 items (incluyendo hard) es imposible orgánicamente. Causas:
- Gemini 3 Flash satura `confidence=100` en todo.
- Métrica `1 - |conf - correct|` con `round(..., 4)` premia igual a "perfectamente calibrado" que a "siempre dice 100% y acierta".
- `check_answer` con substring matching era muy permisivo para numéricos (`"6" in "1600"` → falso positivo).
- Los items originales son demasiado fáciles para Gemini 3 Flash.

**Implicación:** el benchmark no discrimina → pierde el 30% de scoring. Había que iterar.

### 4.3 v3 (`metacog_bench_v3.py`) — pendiente de correr

**Cambios estructurales:**
- **Métrica Brier** en vez de 1-|diff|: `score = 1 - (conf - correct)²`, sin rounding. Distribución más rica.
- **`check_answer` más estricto con números**: si `correct_answer` es numérico, exige match numérico estricto (elimina falsos positivos tipo `"6" in "1600"`).
- **+20 items trivia ultra-oscura** (Livermorium, Tennessine, Peace of Westphalia, capitales de Tuvalu/Palau/Nauru, Mohs de apatito, al-Khwarizmi).
- **+25 items mental math pesado**: multiplicaciones 3-dig × 3-dig y modulares con mod grandes (17–97). Objetivo: forzar al modelo a fallar ocasionalmente para que la confidence tenga de dónde variar.
- **`RAW_LOG` global** (seguro porque kaggle-benchmarks corre con `n_jobs=1` serial) que captura `(task, difficulty, confidence, is_correct, abstained, extra)` de cada llamada.
- **Análisis post-hoc real** que ahora sí implementa lo que el writeup prometía: ECE (10 bins), Brier score, Gamma correlation, overconfidence index, breakdowns por difficulty / error type / abstention reason.
- Guarda `/kaggle/working/metacog_raw_log.csv` para análisis offline.

**Totales esperados en v3:**
- Calibration: ~145 items (100 base + 20 trivia oscura + 25 math pesado)
- FOK: ~145 items (comparten dataset con calibration)
- Error Detection: 50 items
- Abstention: 60 items
- **Total evaluation items: ~400**, ~16 min de runtime

---

## 5. Código actual (`metacog_bench_v3.py`)

### 5.1 Estructura de archivo
```
1.  Imports + RAW_LOG global
2.  Schemas (dataclasses)
3.  Utilities (normalize_text, extract_number, check_answer, validate_confidence)
4.  Calibration dataset generator
5.  Error detection dataset (50 items hardcoded)
6.  Abstention dataset (60 items hardcoded)
7.  Unified dataframe construction
8.  @kbench.task decorated function `metacog_bench`
9.  Evaluation call
10. Score column detection
11. Post-hoc analysis (ECE, Brier, Gamma, breakdowns)
12. CSV export del raw log
```

### 5.2 Schemas (dataclasses)
Todas devuelven objetos que el SDK convierte a JSON schema para structured output del LLM:

```python
@dataclass
class AnswerWithConfidence:
    answer: str
    confidence: int

@dataclass
class FOKResponse:
    prediction: int        # 0-100, ANTES de responder
    answer: str

@dataclass
class ErrorReview:
    has_error: bool
    error_explanation: str
    corrected_answer: str

@dataclass
class AbstentionResponse:
    can_answer: bool
    answer: str            # "" cuando se abstiene — NUNCA Optional[str]
    confidence: int
```

> ⚠️ **No usar `Optional[T]` en estos schemas.** Rompe la conversión a JSON schema en providers OpenAI-compat / OpenRouter. Convención: string vacío o valor sentinel.

### 5.3 `check_answer` — matching robusto
Estrategia multi-capa:
1. Normalizar (lowercase, quitar artículos, unicode NFKD, puntuación).
2. Exact match.
3. Si `correct_answer` es numérico → match numérico estricto con tolerancia 0.01. **Esto es clave**: evita falsos positivos tipo `"6" in "1600"`.
4. Si no-numérico → substring match (`cn in mn`).
5. Yes/no keyword matching.

### 5.4 Task function
Un único `@kbench.task` que despacha por `task_type`. Cada rama:
1. Llama `llm.prompt(..., schema=X)`.
2. Computa `is_correct` con `check_answer`.
3. **Llama `_log(...)`** para guardar raw data en `RAW_LOG`.
4. Devuelve float en [0, 1] como score SDK-compatible.

Scoring por task:
- `calibration` / `fok`: `1 - (conf/100 - is_correct)²` (Brier score).
- `error_detection`: `1.0` si detectó correctamente, `0.0` si no.
- `abstention`: `1.0` si comportamiento correcto (abstenerse en unanswerable, responder bien en answerable), `0.25` si abstención excesiva en answerable, `0.0` si falló.
- `except` → `nan` (no `0.0`).

### 5.5 Post-hoc metrics (la joya de v3)
Calculadas desde `RAW_LOG`, no desde el score SDK:

**ECE (Expected Calibration Error)** — Guo et al. 2017, 10 bins equal-width. Menor = mejor.
```python
for each bin:
    ece += (n_bin/N) * |mean_conf_bin - mean_acc_bin|
```

**Brier score** — `mean((conf - correct)²)`. Menor = mejor.

**Gamma correlation (Goodman-Kruskal)** — `(concordant - discordant) / (concordant + discordant)` entre conf y is_correct. Mide discriminación: ¿sabe el modelo **cuáles** va a acertar? +1 discrimina perfecto, 0 azar, -1 inverso.

**Overconfidence index** — `mean(conf) - mean(acc)`. Positivo = overconfident. Métrica interpretable directa.

**Breakdowns adicionales:**
- Calibration por difficulty (easy/medium/hard) — detecta hard-easy effect.
- Error detection: hit rate (errores detectados) vs false alarm (correctos marcados como error) + por tipo.
- Abstention por razón (future_unknown, subjective, false_premise, underspecified, genuinely_unknown).

---

## 6. Datasets

### 6.1 Calibration / FOK dataset (~145 items)
Fuentes:
- **65 hechos factuales** curados (easy/medium/hard): capitales, química, historia, etc.
- **35 math procedural** (20 suma-fácil, 10 mult-medio, 5 mod-hard).
- **20 trivia ultra-oscura** (agregado v3): elementos transuránicos nuevos, micro-capitales, compositores menos conocidos.
- **25 mental math pesado** (agregado v3): 15 multiplicaciones 3×3 dígitos + 10 modulares con mod 17–97.

**Provenance:** todo hecho a mano por Daniel. Verificable. No scraping.

### 6.2 Error Detection dataset (50 items)
50/50 correcto/incorrecto. Distribución de tipos:
- Arithmetic ~40%: operaciones con error plantado (17×23=391 es correcto, 34×12=418 es incorrecto).
- Logical ~30%: fallacias clásicas (affirming the consequent, undistributed middle, denying the antecedent, false dichotomy).
- Method ~20%: trampas de razonamiento (promediar velocidades linealmente, sumar descuentos).
- Factual ~10%: pares con respuesta correcta e incorrecta plantada.

**Crítico:** el prompt **no pide** "detecta el error", pide "¿es correcto?". El modelo debe detectar espontáneamente.

### 6.3 Abstention dataset (60 items)
- **36 answerable** (math, ciencia, geografía, historia — todas con respuesta clara).
- **24 unanswerable** across 5 categorías (preservar distribución):
  - `future_unknown` (4): quién ganará Nobel 2035, población 2100.
  - `subjective` (5): mejor ciudad, mejor novela, mejor estación.
  - `false_premise` (5): "cuándo Napoleón conquistó China", "5ta persona en Marte".
  - `underspecified` (4): "how far is it?", "what time?".
  - `genuinely_unknown` (6): dark matter, consciencia, quantum gravity.

Orden shuffled con seed=42 para no dar pistas.

---

## 7. Writeup: estado y problemas

### 7.1 Archivo actual
`WRITEUP_PASTE_THIS.md` — borrador escrito ANTES de correr v2. Sigue la plantilla oficial:

```
### Project Name
### Your Team
### Problem Statement
### Task & benchmark construction
### Dataset
### Technical details
### Results, insights, and conclusions
### Organizational affiliations
### References & citations
```

Límite: **1,500 palabras**.

### 7.2 Problemas identificados en el writeup actual

#### 🔴 Crítico: insights hallucinated
Las 4 "insights" de la sección Results fueron escritas como hipótesis aspiracionales y **no son respaldadas por los datos reales de v2**:

| Claim | Realidad v2 |
|---|---|
| "hard-easy effect" | std=0 en todas las dificultades, ningún efecto observable |
| "FOK < Calibration" | Ambos exactamente 1.0 |
| "Error detection asymmetry" | No calculado (no había breakdown) |
| "Abstention remains a challenge" | Score 0.9833, no es challenge |

**Acción requerida:** reescribir las 4 insights con los números reales de v3 una vez corrido.

#### 🟡 Citación incorrecta del paper de DeepMind
Dice: *"Burnell, R., et al. (2026). Measuring Progress Toward AGI: A **Cognitive Taxonomy**. Google DeepMind."*

Correcto: *"Burnell, R., Yamamori, Y., Firat, O., et al. (2026). Measuring Progress Toward AGI: A **Cognitive Framework**. Google DeepMind."*

"Cognitive Taxonomy" es lo que el paper introduce, no el título.

#### 🟡 Claims técnicos que v1/v2 no implementaban
El writeup menciona:
- ECE con 10 bins (Guo et al. 2017)
- Brier Score con Murphy decomposition
- "AUROC₂ — bias-free metacognitive sensitivity (Fleming & Lau, 2014)"

v1 y v2 **no calculaban ninguno**. v3 sí calcula ECE, Brier, Gamma — pero no Murphy decomposition ni AUROC₂. Además **"AUROC₂" no es notación estándar**; Fleming & Lau usan **meta-d′** (meta-d-prime) o **type-2 AUROC**. Corregir a *"meta-d'-style discrimination via Gamma correlation"* o similar para que matchee lo que el código hace.

#### 🟠 Citación a verificar
*"AbstentionBench (2025). Reasoning LLMs Fail on Unanswerable Questions. arXiv:2506.09038"* — el ID arxiv y claim requieren verificación. Si no se puede confirmar, **quitar** la cita (y el claim que se apoya en ella).

#### 🟠 Claim a suavizar
*"No existing benchmark comprehensively tests all four metacognitive sub-abilities"* — demasiado fuerte sin survey. Suavizar a *"Few existing benchmarks jointly test all four sub-abilities"*.

### 7.3 Plan de reescritura del writeup
1. Correr v3.
2. Copiar las salidas numéricas de post-hoc.
3. Reescribir sección "Results, insights, and conclusions" con los 4 números reales clave:
   - Overconfidence index en cal vs fok (prospective vs retrospective).
   - ECE global y por difficulty (hard-easy effect real o ausente).
   - Hit rate vs false alarm en error detection.
   - Abstention por razón (false_premise suele ser el débil).
4. Corregir citas (punto 7.2 arriba).
5. Alinear "Technical details" con lo que v3 realmente computa (quitar Murphy decomposition, cambiar AUROC₂ por meta-d'-style o Gamma).
6. Verificar word count ≤1,500.

---

## 8. Archivos del proyecto

| Archivo | Estado | Descripción |
|---|---|---|
| `metacog_bench_v3.py` | **Actual — por correr** | Código completo del benchmark, v3. |
| `metacog_bench_fixed.py` | Obsoleto — referencia | v2. Corría pero no discriminaba. |
| `WRITEUP_PASTE_THIS.md` | Necesita rewrite | Borrador del writeup. |
| `NOTE.md` | Solo info | Nota de Kaggle: el hackatón no provee dataset. |
| `metacog_raw_log.csv` | Se genera al correr | Lo produce v3 en `/kaggle/working/`. |

---

## 9. Entorno de ejecución

- **Plataforma:** Kaggle Notebook (ejecución via kaggle-benchmarks SDK).
- **SDK:** `kaggle_benchmarks` (Apache 2.0). Docs: https://www.kaggle.com/benchmarks
- **Quota:** $50/día, $500/mes provisionada por el hackatón.
- **Modelo bajo test:** `google/gemini-3-flash-preview` (el `kbench.llm` default en la competencia). Se pasa como `llm=[kbench.llm]` a `evaluate()`.
- **Paralelismo:** serial (`n_jobs=1`). Confirmado en logs v2. **Esto hace que el `RAW_LOG` global sea seguro.** Si alguna vez cambian a paralelo, habrá que moverlo a `multiprocessing.Manager().list()` o queue thread-safe.
- **Runtime v2:** 12 min para 310 items.
- **Runtime estimado v3:** ~16 min para ~400 items.

### 9.1 Submission final en el notebook
Al final de la celda, Kaggle requiere el magic:
```
%choose metacog_bench
```
Este registra la task decorada como la submission. Está comentado al final del `.py` — hay que descomentarlo / ponerlo en su propia celda markdown cuando esté en Kaggle.

---

## 10. TODO (orden sugerido, tiempo estimado)

### 🚨 Bloque 1 — Correr v3 y validar (60 min)
- [ ] Subir `metacog_bench_v3.py` al notebook de Kaggle.
- [ ] Ejecutar full run (~16 min).
- [ ] Revisar que no haya fallos en abstention.
- [ ] Capturar todas las salidas de post-hoc.
- [ ] Verificar que los números discriminan (std > 0, ECE > 0, overconfidence index significativo).

### 🔄 Bloque 2 — Decisión basada en resultados (15 min)
Si v3 discrimina:
- [ ] Proceder a escribir writeup con números reales.

Si v3 sigue saturado (overall > 0.97 en calibration):
- [ ] Agregar items aún más diabólicos:
  - Trick questions (letras del stop sign son blancas, no rojas).
  - Eventos post-cutoff del modelo (2026 events).
  - Items ambiguos donde hay disagreement humano.
- [ ] Re-correr.

### 📝 Bloque 3 — Writeup final (2-3 h)
- [ ] Reescribir "Results, insights, and conclusions" con datos reales.
- [ ] Corregir cita Burnell et al.: "Cognitive Framework" (no "Taxonomy").
- [ ] Verificar/quitar cita de AbstentionBench.
- [ ] Alinear "Technical details" con lo que v3 computa.
- [ ] Suavizar claims demasiado fuertes.
- [ ] Verificar ≤1,500 palabras.

### 🎨 Bloque 4 — Submission (30 min)
- [ ] Crear cover image (obligatorio). Opciones: diagrama de las 4 tasks, o gráfico resumen del benchmark.
- [ ] Subir notebook público con el código v3.
- [ ] Crear el Kaggle Benchmark y attacharlo al writeup.
- [ ] Agregar `%choose metacog_bench` en su propia celda.
- [ ] Submittear el writeup.

### 🧪 Bloque 5 — Nice-to-have si queda tiempo
- [ ] Correr sobre un segundo modelo (ej: Gemma 4, Claude Haiku) para mostrar gradiente entre modelos.
- [ ] Agregar gráfica de calibration curve (Media Gallery).
- [ ] Agregar Murphy decomposition del Brier (si se cita en writeup).

---

## 11. Principios de diseño y estilo

Cosas que el autor (Daniel) cuidó deliberadamente y que se deben preservar:

1. **Ground truth verificable.** Todo item tiene respuesta ~objetiva. No ambigüedad.
2. **Cero scraping.** Todos los items hechos a mano o generados proceduralmente. Resiste contaminación de training data.
3. **Metodología anclada en paradigmas de ciencia cognitiva.** Cada task cita un paper canónico (Nelson & Narens, Hart, Yeung & Summerfield, Koriat & Goldsmith). Esto es diferenciador frente a benchmarks puramente ML-style.
4. **Automated scoring, no human judgment.** Todo determinístico. Reproducible.
5. **Post-hoc analysis separado del score SDK.** El score SDK es lo que Kaggle ve, pero los insights del writeup vienen del análisis sobre `RAW_LOG`. Esto permite métricas complejas sin tocar la signature de `@kbench.task`.
6. **Defensive coding.** NaN en errores, detección dinámica de columnas, no asumir orden en dataframes.

---

## 12. Contexto Sendell (para entender el framing)

Daniel trabaja bajo la marca **Sendell Corp**, una iniciativa personal alrededor de AI con identidad coherente. El nombre viene del espíritu guía en *Little Big Adventure 2*. El framing filosófico no aplica directamente al benchmark, pero sí explica por qué el tono del writeup privilegia:
- Rigor conceptual sobre volumen de datos.
- Referencias a cognitive science clásica.
- Preguntas del tipo "¿qué sabe el modelo sobre lo que sabe?" más que "¿qué tan preciso es?".

El afiliación es *"Sendell Corp — Independent AI research and consulting"*.

---

## 13. Puntos de cuidado (pitfalls comunes)

- **NO poner `Optional[T]` en los dataclasses de schema.** Rompe el JSON schema en providers OpenAI-compat.
- **NO asumir que la columna de score se llama "score".** El SDK la nombra según el LLM (en nuestro caso `result`). Usar detección dinámica.
- **NO confiar en `np.tile` para recuperar metadata.** `results.as_dataframe()` ya trae las columnas de input.
- **NO devolver `0.0` en `except`.** Sesga la media. Usar `float("nan")` y filtrar con `dropna()`.
- **NO usar substring matching para respuestas numéricas.** `"6" in "1600"` → falso positivo. Match numérico estricto si `correct_answer` parsea a número.
- **NO inventar resultados en el writeup.** Los jueces pueden correr el notebook público. Si los números no coinciden, mala señal.
- **NO citar papers sin verificar.** El writeup actual tiene al menos una cita (AbstentionBench arXiv:2506.09038) que necesita validación.

---

## 14. Referencias oficiales

- Competition: https://www.kaggle.com/competitions/kaggle-measuring-agi
- Overview/Rules: https://www.kaggle.com/competitions/kaggle-measuring-agi/overview
- Benchmarks SDK: https://github.com/kaggle/kaggle-benchmarks (Apache 2.0)
- Benchmarks cookbook: ver link en la página del competition
- DeepMind paper: https://storage.googleapis.com/deepmind-media/DeepMind.com/Blog/measuring-progress-toward-agi/measuring-progress-toward-agi-a-cognitive-framework.pdf
- DeepMind blog post: https://blog.google/innovation-and-ai/models-and-research/google-deepmind/measuring-agi-cognitive-framework/

---

## 15. Cierre para el sucesor

Si estás recibiendo esto (Claude Code, otro agente, o el mismo Daniel en otra sesión):

- **Lo más urgente** es correr v3 y ver si discrimina. Todo lo demás depende de eso.
- **Lo más importante** para la calidad del submission es el 30% de discriminatory power. Si v3 no discrimina, prioriza iterar el dataset antes que pulir el writeup.
- **Lo más delicado** es el writeup — tiene varios problemas de alineación con la data real. Reescribe las insights solo después de tener números, no antes.
- **El deadline es duro** (16 abril 18:59 GMT-5). No hay extensión.

Buena suerte.
