"""Entrena el modelo "¿Va a llegar tarde el pedido?" y lo guarda en models/.

Uso:
    python src/train.py --version v1
    python src/train.py --version v2 --min-f1 0.68

Pasos:
    1. Carga y limpia los datos (igual que el notebook).
    2. Separa entrenamiento / prueba (misma semilla que el notebook).
    3. Entrena la tubería con los hiperparámetros elegidos en el notebook y la mide en la prueba.
    4. Barrera: si el F1 en la prueba no llega al mínimo, no guarda nada.
    5. Reentrena con TODOS los datos y guarda la tubería (.joblib) + sus datos (.json).
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import sklearn
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

RAIZ = Path(__file__).resolve().parent.parent
DATOS = RAIZ / "data" / "raw" / "delivery_50000.csv"
CARPETA_MODELOS = RAIZ / "models"

SEMILLA = 42
TAMANO_PRUEBA = 0.2
F1_MINIMO = 0.65          # barrera: por debajo de esto el modelo no se guarda
F1_LINEA_BASE = 0.249     # F1 al azar (notebook, paso 3)

CAT_COLS = ["zona", "tipo_comida", "metodo_pago", "clima", "vehiculo"]
NUM_COLS = ["distancia_km", "cantidad_items", "importe", "cliente_nuevo", "pedidos_previos",
            "temperatura", "repartidores_disponibles", "pedidos_activos_zona",
            "tiempo_preparacion_estimado", "tiempo_prometido_min", "hora", "dia_semana"]
OBJETIVO = "llego_tarde"

# Ganadores de RandomizedSearchCV en el notebook (paso 5)
HIPERPARAMETROS = {
    "n_estimators": 297,
    "learning_rate": 0.034934962585119265,
    "max_depth": 5,
    "min_child_weight": 2,
    "subsample": 0.9265727492877536,
    "colsample_bytree": 0.8641081743059298,
    "scale_pos_weight": 1.9970611061113828,
}


def cargar_y_limpiar(ruta):
    df = pd.read_csv(ruta)
    df["tipo_comida"] = df["tipo_comida"].str.lower()
    df = df.drop_duplicates(subset="id_pedido")
    df = df[df["cancelado"] == 0]
    df = df[(df["tiempo_real_min"] != 999) & (df["importe"] > 0)]
    df["distancia_km"] = df["distancia_km"].abs()

    df["fecha_hora"] = pd.to_datetime(df["fecha_hora"])
    df["hora"] = df["fecha_hora"].dt.hour
    df["dia_semana"] = df["fecha_hora"].dt.day_of_week

    X = df[CAT_COLS + NUM_COLS]
    y = df[OBJETIVO].astype(int)
    return X, y


def crear_tuberia():
    preprocesador = ColumnTransformer([
        ("num", Pipeline([("rellenar", SimpleImputer(strategy="median")),
                          ("escalar", StandardScaler())]), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
    ])
    modelo = XGBClassifier(random_state=SEMILLA, n_jobs=1, eval_metric="logloss", **HIPERPARAMETROS)
    return Pipeline([("pre", preprocesador), ("modelo", modelo)])


def hash_archivo(ruta):
    return hashlib.sha256(Path(ruta).read_bytes()).hexdigest()[:16]


def main():
    parser = argparse.ArgumentParser(description="Entrena el modelo de pedidos tarde.")
    parser.add_argument("--version", required=True, help="nombre de la versión, por ejemplo v1")
    parser.add_argument("--min-f1", type=float, default=F1_MINIMO,
                        help=f"F1 mínimo en la prueba para guardar (por defecto {F1_MINIMO})")
    args = parser.parse_args()

    ruta_modelo = CARPETA_MODELOS / f"modelo_tarde_{args.version}.joblib"
    ruta_info = CARPETA_MODELOS / f"modelo_tarde_{args.version}.json"

    # Versionar: nunca pisar un modelo que ya existe
    if ruta_modelo.exists() or ruta_info.exists():
        sys.exit(f"ERROR: la versión '{args.version}' ya existe en {CARPETA_MODELOS}. Usá otra --version.")

    # 1-2. Datos y separación (igual que el notebook)
    X, y = cargar_y_limpiar(DATOS)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TAMANO_PRUEBA, random_state=SEMILLA, stratify=y)

    # 3. Entrenar y medir en la prueba
    tuberia = crear_tuberia().fit(X_train, y_train)
    pred = tuberia.predict(X_test)
    metricas = {
        "f1": round(f1_score(y_test, pred), 4),
        "roc_auc": round(roc_auc_score(y_test, tuberia.predict_proba(X_test)[:, 1]), 4),
        "precision": round(precision_score(y_test, pred), 4),
        "recall": round(recall_score(y_test, pred), 4),
    }
    print(f"Prueba -> F1 = {metricas['f1']:.4f} | ROC-AUC = {metricas['roc_auc']:.4f} "
          f"| precision = {metricas['precision']:.4f} | recall = {metricas['recall']:.4f}")

    # 4. Barrera
    if metricas["f1"] < args.min_f1:
        sys.exit(f"NO SE GUARDA: F1 = {metricas['f1']:.4f} es menor que el mínimo {args.min_f1}.")

    # 5. Reentrenar con todos los datos y guardar la tubería completa
    tuberia_final = crear_tuberia().fit(X, y)
    CARPETA_MODELOS.mkdir(exist_ok=True)
    joblib.dump(tuberia_final, ruta_modelo)

    info = {
        "version": args.version,
        "fecha_entrenamiento": datetime.now().isoformat(timespec="seconds"),
        "pregunta": "¿Va a llegar tarde el pedido? (1 = sí, 0 = no)",
        "modelo": "XGBClassifier dentro de una Pipeline (imputar + escalar + one-hot)",
        "archivo_modelo": ruta_modelo.name,
        "datos": {"archivo": DATOS.relative_to(RAIZ).as_posix(), "sha256_16": hash_archivo(DATOS),
                  "filas_limpias": int(len(X)), "pct_tarde": round(float(y.mean()), 4)},
        "metricas_prueba": metricas,
        "linea_base_f1": F1_LINEA_BASE,
        "f1_minimo_exigido": args.min_f1,
        "hiperparametros": HIPERPARAMETROS,
        "columnas_categoricas": CAT_COLS,
        "columnas_numericas": NUM_COLS,
        "versiones": {"python": sys.version.split()[0], "scikit-learn": sklearn.__version__,
                      "xgboost": xgboost.__version__, "pandas": pd.__version__},
    }
    ruta_info.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Guardado: {ruta_modelo.relative_to(RAIZ)} y {ruta_info.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
