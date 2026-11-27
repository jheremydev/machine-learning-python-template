# Parte 2 · Del notebook a `train.py`

Pregunta: **¿Va a llegar tarde el pedido?** · Script: `src/train.py` · Modelo: `models/modelo_tarde_v1.joblib` + `.json`

```bash
cd ml
python src/train.py --version v1                 # entrena, mide, guarda
python src/train.py --version v2 --min-f1 0.68   # exigir otro F1 mínimo
```

## 9 · Qué pasa al script

| Se queda en el notebook | Pasa al script |
|---|---|
| Explorar los datos, gráficos | La limpieza (las mismas reglas) |
| Comparar modelos | La tubería final (preprocesador + XGBoost) |
| Buscar hiperparámetros (`RandomizedSearchCV`) | Los hiperparámetros ganadores, escritos fijos |
| Analizar dónde se equivoca | Medir en la prueba, la barrera y guardar |

**Por qué:** el notebook sirve para **decidir** (probar, comparar, equivocarse). El script solo **repite la receta final** igual cada vez, sin pasos manuales. Buscar hiperparámetros otra vez en cada entrenamiento sería lento y podría dar otro modelo.

## 10 · El primer `train.py`

**Sí, da exactamente lo mismo.** Comparé las 9.374 predicciones de la prueba: el notebook y el script coinciden en todas (0 diferencias), con **F1 = 0,7050** en los dos. Para eso usan la misma limpieza, la misma semilla (`random_state=42`) y la misma separación 80/20 estratificada. También usan los hiperparámetros con todos sus decimales.

## 11 · Guardar

- **Reentrenar con todos los datos:** la prueba ya cumplió su función, que era medir una sola vez cuánto vale el modelo. Para el modelo que se va a usar conviene aprovechar también ese 20 %: más pedidos para aprender da un modelo igual o mejor. Las métricas del `.json` son las medidas en la prueba **antes** de reentrenar.
- **Guardar la tubería entera:** el modelo solo entiende números ya preparados. La tubería incluye rellenar vacíos con la mediana, escalar y pasar las categorías a one-hot, con los valores aprendidos en el entrenamiento. Si guardara solo el XGBoost, la app tendría que repetir esos pasos a mano y cualquier diferencia daría predicciones erróneas sin avisar. Con la tubería, la app le pasa el pedido tal cual.

## 12 · La barrera

**Umbral: F1 ≥ 0,65 en la prueba** (se puede cambiar con `--min-f1`). Elegí este valor porque:
- está muy por encima de la línea base (0,25),
- y está por debajo de lo esperado (~0,70) con un margen razonable. Si un reentrenamiento baja de 0,65, algo se rompió (datos, limpieza) y es mejor no guardar.

**Lo comprobé:** con `--min-f1 0.9` el script imprime `NO SE GUARDA: F1 = 0.7050 es menor que el mínimo 0.9.`, termina con error y `models/` queda sin archivos nuevos.

## 13 · Versionar

- `--version` es **obligatorio** y forma el nombre del archivo: `modelo_tarde_v1.joblib` y `modelo_tarde_v1.json`.
- Si esa versión ya existe, el script **se niega** y termina antes de entrenar: `ERROR: la versión 'v1' ya existe`. Así nunca se pisa un modelo.
- El `.json` dice qué hay en cada archivo:
  - fecha de entrenamiento,
  - datos usados (archivo, huella sha256, filas, % tarde),
  - métricas en la prueba y el F1 mínimo exigido,
  - hiperparámetros y columnas que espera,
  - versiones de Python, scikit-learn, XGBoost y pandas.

## 14 · Para cerrar

Si el modelo se usara mañana en la app, miraría:

1. **El F1 real, cada semana.** Cuando los pedidos llegan, ya se sabe si llegaron tarde: comparo con lo que predijo el modelo. Si el F1 baja de ~0,65, hay que revisar.
2. **El % de pedidos que marca como tarde.** Hoy marca ~29 %. Si de golpe marca 10 % o 60 %, algo cambió.
3. **Los datos que entran.** Vigilaría tres cosas:
   - zonas o tipos de comida nuevos, que el modelo ignora,
   - más vacíos de lo normal,
   - cambios en la distribución (más pedidos en bici, más lluvia, nuevas horas pico).
4. **Cambios en la app.** Si cambia cómo se calcula `tiempo_prometido_min` o la tolerancia de 5 minutos para "tarde", el modelo queda desactualizado y hay que reentrenar (`--version v2`).
