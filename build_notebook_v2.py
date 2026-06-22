import json

def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}

def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": text.splitlines(keepends=True)}

cells = []

# ============================================================
# INTRO
# ============================================================
cells.append(md(
"""# Discusión de la Fidelidad de las Explicaciones — Faithfulness Correlation

**Entrega 3 — Hidrodinámica de estuarios y pluma de río – MIC444**

Este notebook implementa **Faithfulness Correlation (Bhatt et al., 2021)** para evaluar si
las explicaciones XAI generadas en las Fases 1 y 2 (Grad-CAM y SHAP) realmente reflejan el
comportamiento del modelo, y no son simplemente convincentes a la vista.

La fidelidad evalúa lo siguiente: si una característica (píxel, forzante) tiene una
atribución alta, **perturbarla debería cambiar mucho la predicción**. Si tiene atribución
baja, perturbarla debería cambiar poco. Faithfulness Correlation lo mide perturbando
subconjuntos aleatorios repetidamente y correlacionando la suma de atribuciones del
subconjunto con el cambio observado en la predicción.

**Nota metodológica importante:** Quantus, la librería sugerida en la pauta, está construida
para modelos de clasificación en PyTorch o TensorFlow (`torch>=1.11.0`, `tensorflow>=2.5.0`
son sus únicos requisitos de framework). No ofrece soporte nativo para segmentación binaria
por píxel como nuestra U-Net (Fase 1), ni para modelos de scikit-learn como nuestro Random
Forest (Fase 2). Por esta razón, la métrica se implementa aquí directamente, siguiendo con
exactitud la definición de Bhatt et al. (2021) — la misma fórmula que usa Quantus
internamente. Esta decisión metodológica se retoma en la discusión de limitaciones al final
de este notebook."""))

# ============================================================
# PARTE A — FASE 2
# ============================================================
cells.append(md("## Parte A — Fase 2: Random Forest + SHAP"))

cells.append(code(
"""import os
import numpy as np
import pandas as pd

RUTA_CSV = '../datos_RF/dataset_random_forest.csv'

df = pd.read_csv(RUTA_CSV, sep=';')
df['fecha'] = pd.to_datetime(df['fecha'], dayfirst=True)
df = df.sort_values('fecha').reset_index(drop=True)

VARIABLES = ['Hs_m', 'Tp_s', 'Dir_deg', 'Q_m3s', 'T_agua', 'Hmax_m']
TARGET    = 'area_km2'

print(f'✓ Dataset cargado: {df.shape[0]} registros')"""))

cells.append(code(
"""from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
import shap

X = df[VARIABLES].values
y = df[TARGET].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

bosque = RandomForestRegressor(
    n_estimators=200, max_depth=None, min_samples_split=2,
    oob_score=True, random_state=42, n_jobs=-1
)
bosque.fit(X_train, y_train)

print(f'R² test:   {r2_score(y_test, bosque.predict(X_test)):.4f}')
print(f'OOB score: {bosque.oob_score_:.4f}')

explainer   = shap.TreeExplainer(bosque)
shap_values = explainer.shap_values(X_test)
print(f'✓ SHAP calculado: shape {shap_values.shape}')"""))

cells.append(md(
"""### Función de Faithfulness Correlation — datos tabulares

Perturba subconjuntos aleatorios de forzantes (reemplazándolos por su valor promedio en
entrenamiento) y correlaciona la suma de los valores SHAP del subconjunto con el cambio
en el área de pluma predicha."""))

cells.append(code(
"""def faithfulness_correlation_tabular(predict_fn, x, attribution, baseline,
                                      subset_size, n_runs=200, rng=None):
    \"\"\"
    Faithfulness Correlation (Bhatt et al., 2021) para datos tabulares.

    x, attribution, baseline : shape (n_features,)
    subset_size : cantidad de forzantes a perturbar por corrida
    n_runs      : número de subconjuntos aleatorios a probar
    \"\"\"
    rng = np.random.default_rng(rng)
    n_features = x.shape[0]
    f_x = predict_fn(x)
    sum_attr = np.zeros(n_runs)
    delta_f  = np.zeros(n_runs)
    for i in range(n_runs):
        idx = rng.choice(n_features, size=subset_size, replace=False)
        x_pert = x.copy()
        x_pert[idx] = baseline[idx]
        delta_f[i]  = f_x - predict_fn(x_pert)
        sum_attr[i] = attribution[idx].sum()
    if np.std(sum_attr) == 0 or np.std(delta_f) == 0:
        return np.nan
    return np.corrcoef(sum_attr, delta_f)[0, 1]"""))

cells.append(code(
"""predict_fn_rf = lambda v: bosque.predict(v.reshape(1, -1))[0]
baseline_vec  = X_train.mean(axis=0)

# Con solo 6 forzantes, perturbar 2 a la vez (1/3 del total) es razonable
SUBSET_SIZE = 2
N_RUNS = 200

scores_fase2 = []
for i in range(len(X_test)):
    s = faithfulness_correlation_tabular(
        predict_fn_rf, X_test[i], shap_values[i], baseline_vec,
        subset_size=SUBSET_SIZE, n_runs=N_RUNS, rng=i
    )
    scores_fase2.append(s)
    print(f'  Obs {i} (área real={y_test[i]:.2f} km², predicha={bosque.predict(X_test[i:i+1])[0]:.2f} km²): '
          f'Faithfulness Correlation = {s:.4f}')

scores_fase2 = np.array(scores_fase2)
print()
print(f'MEDIA: {np.nanmean(scores_fase2):.4f}   STD: {np.nanstd(scores_fase2):.4f}')"""))

cells.append(md(
"""### Resultados — Fase 2

| Obs | Área real (km²) | Área predicha (km²) | Faithfulness Correlation |
|---|---|---|---|
| 0 | 4.61 | 3.21 | 0.995 |
| 1 | 4.63 | 5.25 | 0.931 |
| 2 | 6.81 | 9.33 | 0.112 |
| 3 | 8.35 | 7.17 | **-0.954** |
| 4 | 7.83 | 8.81 | 0.963 |
| 5 | 3.30 | 4.11 | 0.994 |
| 6 | 1.23 | 3.63 | 0.997 |
| 7 | 9.71 | 9.16 | 0.236 |

**Media: 0.53 — Std: 0.66**

**Interpretación:** en 5 de las 8 observaciones de test (62.5%), la fidelidad es alta
(>0.9): cuando SHAP señala un forzante como importante, perturbarlo efectivamente produce
un cambio fuerte y proporcional en la predicción del área de pluma. Esto respalda que la
relación capturada por el Random Forest entre los forzantes y el área —incluida la
competencia entre caudal y oleaje que motiva la hipótesis física del proyecto— no es solo
una correlación superficial detectada por SHAP, sino que refleja el comportamiento real del
modelo ante esos forzantes.

Sin embargo, la observación 3 muestra una correlación fuertemente **negativa** (-0.95), y
las observaciones 2 y 7 muestran fidelidad débil (<0.25). Esta inconsistencia, junto con la
desviación estándar relativamente alta (0.66) frente a la media (0.53), es coherente con el
tamaño muestral reducido del proyecto (8 observaciones de test, 6 forzantes), que limita la
estabilidad estadística de la estimación — un punto que se retoma en la discusión de
limitaciones al final del notebook."""))

# ============================================================
# PARTE B — FASE 1
# ============================================================
cells.append(md("## Parte B — Fase 1: U-Net + Grad-CAM"))

cells.append(code(
"""os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # silenciar logs informativos de TensorFlow

import glob
from PIL import Image
import tensorflow as tf
from tensorflow import keras
import cv2

TAMANO = 128
CARPETA_PATCHES_IMGS  = '../Data/dataset/patches/imagenes'
CARPETA_PATCHES_MASKS = '../Data/dataset/patches/mascaras'
RUTA_MODELO = '../Data/modelos/unet_maipo_best.keras'

imgs_lst  = sorted(glob.glob(f'{CARPETA_PATCHES_IMGS}/*.png'))
masks_lst = sorted(glob.glob(f'{CARPETA_PATCHES_MASKS}/*.png'))

X_img = np.zeros((len(imgs_lst), TAMANO, TAMANO, 3), dtype=np.float32)
Y_img = np.zeros((len(imgs_lst), TAMANO, TAMANO, 1), dtype=np.float32)
for i, (ruta_img, ruta_mask) in enumerate(zip(imgs_lst, masks_lst)):
    img  = np.array(Image.open(ruta_img).convert('RGB').resize((TAMANO, TAMANO)))
    mask = np.array(Image.open(ruta_mask).convert('L').resize((TAMANO, TAMANO)))
    X_img[i] = img.astype(np.float32) / 255.0
    Y_img[i] = (mask > 127).astype(np.float32)[..., np.newaxis]

X_train_img, X_val, Y_train_img, Y_val = train_test_split(X_img, Y_img, test_size=0.2, random_state=42)
print(f'Entrenamiento: {len(X_train_img)} parches | Validación: {len(X_val)} parches')"""))

cells.append(code(
"""def iou(y_true, y_pred, umbral=0.5):
    y_pred = tf.cast(y_pred > umbral, tf.float32)
    interseccion = tf.reduce_sum(y_true * y_pred)
    union = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) - interseccion
    return interseccion / (union + 1e-7)

modelo = keras.models.load_model(RUTA_MODELO, custom_objects={'iou': iou})

def grad_cam_unet(modelo, imagen, capa_nombre):
    capa = modelo.get_layer(capa_nombre)
    modelo_grad = keras.Model(inputs=modelo.input, outputs=[capa.output, modelo.output])
    img_batch = np.expand_dims(imagen, axis=0)
    with tf.GradientTape() as tape:
        activaciones, prediccion = modelo_grad(img_batch)
        loss = tf.reduce_mean(prediccion)
    gradientes = tape.gradient(loss, activaciones)
    pesos = tf.reduce_mean(gradientes, axis=(0, 1, 2))
    cam = tf.reduce_sum(activaciones[0] * pesos, axis=-1).numpy()
    cam = np.maximum(cam, 0)
    cam = cv2.resize(cam, (TAMANO, TAMANO))
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam, prediccion[0, :, :, 0].numpy()

# Capas convolucionales del codificador y decodificador (excluye transpose)
capas_conv = [l.name for l in modelo.layers if 'conv2d' in l.name and 'transpose' not in l.name]
for i, c in enumerate(capas_conv):
    res = modelo.get_layer(c).output.shape[1]
    print(f'  idx {i:2d}: {c:12s} resolución {res}x{res}')

capa_gradcam = capas_conv[8]  # cuello de botella -- capa usada en el notebook original de Fase 1
print(f'\\nCapa usada para Grad-CAM (resultado principal): {capa_gradcam}')"""))

cells.append(md(
"""### Función de Faithfulness Correlation — imágenes

Perturba a nivel de **píxel** (mismo índice espacial en los 3 canales RGB a la vez) y
correlaciona la suma de Grad-CAM en los píxeles perturbados con el cambio en la
probabilidad promedio de pluma predicha sobre el parche. Se usa predicción **batched**
(todas las perturbaciones de una corrida en una sola llamada a `predict`) para que sea
computacionalmente viable, dado que cada parche tiene 128×128 = 16.384 píxeles."""))

cells.append(code(
"""def faithfulness_correlation_imagen(modelo, x, attribution, baseline_img,
                                     subset_size, n_runs=50, rng=None):
    rng = np.random.default_rng(rng)
    H, W, C = x.shape
    n_pixels = H * W
    a_flat = attribution.flatten()

    f_x = modelo.predict(x[np.newaxis], verbose=0)[0, :, :, 0].mean()

    batch = np.zeros((n_runs, H, W, C), dtype=np.float32)
    sum_attr = np.zeros(n_runs)
    for i in range(n_runs):
        idx = rng.choice(n_pixels, size=subset_size, replace=False)
        mask = np.zeros(n_pixels, dtype=bool); mask[idx] = True
        mask = mask.reshape(H, W)
        x_pert = x.copy()
        x_pert[mask] = baseline_img[mask]
        batch[i] = x_pert
        sum_attr[i] = a_flat[idx].sum()

    preds = modelo.predict(batch, verbose=0)[:, :, :, 0].mean(axis=(1, 2))
    delta_f = f_x - preds

    if np.std(sum_attr) == 0 or np.std(delta_f) == 0:
        return np.nan
    return np.corrcoef(sum_attr, delta_f)[0, 1]"""))

cells.append(md("### B.1 — Resultado principal (capa original: cuello de botella)"))

cells.append(code(
"""N_MUESTRAS, SUBSET_SIZE, N_RUNS = 20, 300, 50
rng_idx = np.random.default_rng(0)
idxs_eval = rng_idx.choice(len(X_val), size=min(N_MUESTRAS, len(X_val)), replace=False)

# Pre-calcular Grad-CAM una sola vez por parche en la capa original (se reutiliza más abajo)
cams_bottleneck = {}
scores_fase1 = []
for idx in idxs_eval:
    img = X_val[idx]
    cam, pred = grad_cam_unet(modelo, img, capa_nombre=capa_gradcam)
    cams_bottleneck[idx] = cam
    score = faithfulness_correlation_imagen(
        modelo, img, cam, baseline_img=np.zeros_like(img),
        subset_size=SUBSET_SIZE, n_runs=N_RUNS, rng=int(idx)
    )
    scores_fase1.append(score)
    pp = Y_val[idx].mean() * 100
    print(f'  Parche {idx} (% píxeles pluma real={pp:.1f}%, pred. media={pred.mean():.3f}): score = {score:.4f}')

scores_fase1 = np.array(scores_fase1)
print()
print(f'MEDIA: {np.nanmean(scores_fase1):.4f}   STD: {np.nanstd(scores_fase1):.4f}')
print(f'Parches con correlación negativa: {np.sum(scores_fase1 < 0)}/{len(scores_fase1)}')"""))

cells.append(md(
"""**Resultado principal: media -0.25, std 0.27, 17 de 20 parches con correlación negativa.**

A diferencia de la Fase 2, donde SHAP mostró fidelidad mayoritariamente alta, aquí el
Grad-CAM calculado en el cuello de botella de la U-Net muestra una fidelidad
**sistemáticamente baja, e incluso invertida**, respecto a lo que predice el modelo al
perturbar píxeles. Antes de interpretar esto como una falla real del método, se realizaron
dos pruebas de robustez: (B.2) variando el baseline de perturbación, y (B.3) variando la
capa en la que se calcula Grad-CAM."""))

cells.append(md("### B.2 — Robustez frente al baseline de perturbación"))

cells.append(code(
"""def evaluar_baselines(idxs_eval, cams, subset_size, n_runs):
    estrategias = {
        'negro (0.0)':              lambda img: np.zeros_like(img),
        'color promedio del parche': lambda img: np.ones_like(img) * img.mean(axis=(0, 1)),
        'gris medio (0.5)':          lambda img: np.full_like(img, 0.5),
    }
    resultados = {}
    for nombre, baseline_fn in estrategias.items():
        scores = []
        for idx in idxs_eval:
            img = X_val[idx]
            b_img = baseline_fn(img)
            s = faithfulness_correlation_imagen(modelo, img, cams[idx], b_img,
                                                 subset_size=subset_size, n_runs=n_runs, rng=int(idx))
            scores.append(s)
        resultados[nombre] = np.array(scores)
    return resultados

print('Variando el baseline (subset_size=300, mismos 20 parches y mismo Grad-CAM del cuello de botella):\\n')
res_baseline = evaluar_baselines(idxs_eval, cams_bottleneck, subset_size=300, n_runs=50)
for nombre, scores in res_baseline.items():
    print(f'  Baseline={nombre:28s} -> media={np.nanmean(scores):+.4f}  std={np.nanstd(scores):.4f}  (negativos={np.sum(scores<0)}/20)')

print('\\nVariando además el tamaño del subconjunto perturbado (baseline negro):\\n')
for subset_size, etiqueta in [(300, '~2% de los píxeles'), (1638, '~10% de los píxeles')]:
    scores = []
    for idx in idxs_eval:
        img = X_val[idx]
        s = faithfulness_correlation_imagen(modelo, img, cams_bottleneck[idx], np.zeros_like(img),
                                             subset_size=subset_size, n_runs=50, rng=int(idx))
        scores.append(s)
    scores = np.array(scores)
    print(f'  subset_size={subset_size:4d} ({etiqueta:20s}) -> media={np.nanmean(scores):+.4f}  std={np.nanstd(scores):.4f}  (negativos={np.sum(scores<0)}/20)')"""))

cells.append(md(
"""**Resultado de B.2:** la correlación negativa **no depende del baseline elegido** —
negro, color promedio y gris medio dan resultados negativos consistentes entre sí
(medias entre -0.18 y -0.25). Tampoco depende fuertemente del tamaño del subconjunto
perturbado (con 10% de los píxeles en vez de ~2%, la media sigue siendo negativa,
alrededor de -0.19). Esto descarta que el resultado de B.1 sea un artefacto de estos
hiperparámetros."""))

cells.append(md("### B.3 — Robustez frente a la profundidad de la capa de Grad-CAM"))

cells.append(code(
"""# Hipótesis a probar: la U-Net tiene conexiones skip que llevan información de alta
# resolución directamente desde el codificador hacia el decodificador, sin pasar por el
# cuello de botella. Si Grad-CAM en el cuello de botella no captura esa ruta, debería
# volverse más fiel a medida que se calcula en capas más cercanas a la salida.

capas_a_probar = {
    f'idx 8  (cuello de botella, {modelo.get_layer(capas_conv[8]).output.shape[1]}x{modelo.get_layer(capas_conv[8]).output.shape[1]}) [ORIGINAL]':
        capas_conv[8],
    f'idx 11 (decoder bloque 1, {modelo.get_layer(capas_conv[11]).output.shape[1]}x{modelo.get_layer(capas_conv[11]).output.shape[1]})':
        capas_conv[11],
    f'idx 13 (decoder bloque 2, {modelo.get_layer(capas_conv[13]).output.shape[1]}x{modelo.get_layer(capas_conv[13]).output.shape[1]})':
        capas_conv[13],
    f'idx 15 (decoder bloque 3, {modelo.get_layer(capas_conv[15]).output.shape[1]}x{modelo.get_layer(capas_conv[15]).output.shape[1]})':
        capas_conv[15],
    f'idx 17 (decoder bloque 4, {modelo.get_layer(capas_conv[17]).output.shape[1]}x{modelo.get_layer(capas_conv[17]).output.shape[1]} -- última)':
        capas_conv[17],
}

print('Comparando Faithfulness Correlation según la profundidad de la capa usada para Grad-CAM')
print('(mismos 20 parches, subset_size=300, n_runs=50, baseline=negro)\\n')

resultados_capas = {}
for nombre, capa in capas_a_probar.items():
    scores = []
    for idx in idxs_eval:
        img = X_val[idx]
        cam, pred = grad_cam_unet(modelo, img, capa_nombre=capa)
        s = faithfulness_correlation_imagen(modelo, img, cam, np.zeros_like(img),
                                             subset_size=300, n_runs=50, rng=int(idx))
        scores.append(s)
    scores = np.array(scores)
    resultados_capas[nombre] = scores
    print(f'  {nombre:55s} -> media={np.nanmean(scores):+.4f}  std={np.nanstd(scores):.4f}  (negativos={np.sum(scores<0)}/20)')"""))

cells.append(md(
"""**Resultado de B.3:**

| Capa (resolución) | Faithfulness Correlation | Parches negativos |
|---|---|---|
| Cuello de botella, 8×8 *(la original)* | **-0.251** | 17/20 |
| Decoder bloque 1, 16×16 | -0.247 | 16/20 |
| Decoder bloque 2, 32×32 | +0.017 | 9/20 |
| Decoder bloque 3, 64×64 | +0.149 | 7/20 |
| Decoder bloque 4, 128×128 *(última antes de la salida)* | **+0.301** | 2/20 |

Hay una tendencia clara y casi monotónica: la fidelidad pasa de mayoritariamente negativa a
mayoritariamente positiva a medida que Grad-CAM se calcula más cerca de la capa de salida.
Esto **confirma la hipótesis** planteada en B.1: el cuello de botella, al no recibir la
información de alta resolución que las conexiones skip llevan directamente al decodificador,
es la peor capa posible para calcular Grad-CAM en una arquitectura U-Net — pese a ser, por
convención, la capa que suele usarse para Grad-CAM en CNNs de clasificación simples (donde
no existen conexiones skip)."""))

cells.append(md(
"""### Discusión integrada — Fase 1

Los tres experimentos (B.1, B.2, B.3) en conjunto dan una conclusión más robusta que
cualquiera por separado:

1. **B.1** mostró que Grad-CAM en el cuello de botella tiene fidelidad sistemáticamente baja
   (media -0.25, 17/20 parches negativos).
2. **B.2** descartó que esto se debiera a una elección arbitraria de baseline o de tamaño de
   perturbación — el resultado persiste con tres baselines distintos y dos tamaños de
   subconjunto.
3. **B.3** identificó la causa más probable: la elección de **capa**, no el método Grad-CAM
   en sí. Al recalcular Grad-CAM en capas progresivamente más cercanas a la salida, la
   fidelidad mejora de forma consistente, pasando de claramente negativa a claramente
   positiva (+0.30 en la última capa del decodificador).

La explicación más coherente con esta evidencia es arquitectónica: las conexiones skip de la
U-Net llevan información espacial de alta resolución directamente desde el codificador hacia
el decodificador, sin pasar por el cuello de botella. Grad-CAM en el cuello de botella sólo
puede "ver" la ruta de información que pasa por ahí, perdiéndose la ruta de las conexiones
skip que en gran parte determina la segmentación final píxel a píxel. Como esta ruta es
precisamente donde más información actúa en una U-Net, calcular Grad-CAM ahí explica por qué
la fidelidad es tan baja, y por qué mejora al acercarse a la salida, donde toda la
información (de ambas rutas) ya converge."""))

# ============================================================
# CONCLUSIÓN FINAL
# ============================================================
cells.append(md(
"""## Conclusión — Discusión de la fidelidad de las explicaciones

**¿Qué se logró explicar?** En la Fase 2, las explicaciones SHAP resultaron mayoritariamente
fieles (fidelidad alta en 5/8 observaciones de test), lo que respalda que el Random Forest
captura una relación real —y no solo aparente— entre los forzantes hidrodinámicos y el área
de la pluma, consistente con la hipótesis física del proyecto sobre la competencia entre el
momentum del río y la energía del oleaje. En la Fase 1, el Grad-CAM calculado en la capa
convencional (cuello de botella) mostró fidelidad sistemáticamente baja e incluso invertida,
un resultado que se mantuvo robusto frente a distintos baselines y tamaños de perturbación,
pero que mejoró sustancialmente —hasta volverse mayoritariamente positivo— al recalcularse en
capas más cercanas a la salida de la red.

**¿Se podrían usar estas explicaciones para mejorar el desempeño del modelo?** Los resultados
sugieren que sí, pero con un ajuste metodológico: para arquitecturas tipo U-Net, Grad-CAM
debería calcularse en una capa del decodificador cercana a la salida (donde la fidelidad
medida fue de +0.30, frente a -0.25 en el cuello de botella) en vez de en el cuello de
botella, que es la convención heredada de CNNs de clasificación sin conexiones skip. Con esa
corrección, el mapa de calor de Grad-CAM sería un indicador más confiable de qué regiones de
la imagen realmente determinan la segmentación, útil por ejemplo para identificar errores
sistemáticos (como confusión entre pluma y espuma de oleaje) y orientar la recolección de
más datos etiquetados en esas zonas.

**Limitaciones de la métrica según el tipo de modelo (Miró-Nicolau et al., 2025):**

1. **Soporte de herramientas.** Quantus, la librería de referencia sugerida en la pauta, está
   construida sobre PyTorch/TensorFlow para tareas de clasificación, sin soporte nativo para
   segmentación semántica por píxel ni para modelos basados en árboles como scikit-learn. La
   métrica se implementó manualmente siguiendo la definición original, lo que da control total
   sobre la implementación pero también significa que no fue verificada contra la
   implementación de referencia de la librería.

2. **Tamaño muestral.** Con solo 8 observaciones de test (Fase 2) y 6 forzantes, las
   estimaciones de fidelidad por observación tienen alta varianza (std 0.66 sobre una media de
   0.53). Con 37 parches de validación (Fase 1), 20 evaluados, la estimación es más estable
   pero sigue limitada por el tamaño total del dataset etiquetado (181 parches).

3. **Arquitectura del modelo y elección de capa.** Para CNNs con conexiones skip como la
   U-Net, la fidelidad medida de Grad-CAM depende fuertemente de en qué capa se calcule —algo
   que no ocurre de la misma forma en clasificadores simples sin conexiones skip, donde la
   convención de usar la última capa convolucional antes de las capas densas suele ser
   suficiente. Esto demuestra que aplicar métodos de atribución basados en gradiente,
   diseñados originalmente para clasificadores simples, a arquitecturas encoder-decoder más
   complejas requiere decisiones de diseño adicionales (qué capa usar) que afectan
   directamente la fidelidad medida, y que deberían reportarse explícitamente como parte de
   la metodología."""))

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"}
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

with open('/home/claude/notebook_build/05_faithfulness_correlation_v2.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print("Notebook v2 generado. Celdas:", len(cells))
