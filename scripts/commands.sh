#!/bin/bash
# =============================================================================
# CyberBattleSim - Comandos para Entrenamiento, Evaluación y Generación de Gráficos
# =============================================================================

# ----------------------------------------------------------------------
# ENTRENAMIENTO DEL MODELO
# ----------------------------------------------------------------------

# === Entrenamiento Rápido (pruebas, ~5-10 min) ===
# Configuración minima para pruebas rapidas
python train_dql.py --train --both --episodes 30 --iterations 5000 --chain_size 6

# === Entrenamiento Medio (balance, ~15-20 min) ===
# Configuración recomendada para desarrollo
python train_dql.py --train --both --episodes 50 --iterations 5000 --chain_size 8

# === Entrenamiento Completo (mejor convergencia, ~30-40 min) ===
# Configuración para mejores resultados
python train_dql.py --train --both --episodes 80 --iterations 6000 --chain_size 10

# === Con parametros personalizados ===
python train_dql.py \
    --train \
    --both \
    --episodes 60 \
    --iterations 5000 \
    --chain_size 8 \
    --gamma 0.015 \
    --learning_rate 0.01 \
    --replay_memory 10000 \
    --batch_size 512 \
    --target_update 10 \
    --epsilon_start 0.90 \
    --epsilon_min 0.10 \
    --epsilon_decay 4000

# === Entrenamiento silencioso (sin output verbose) ===
python train_dql.py --train --both --episodes 50 --iterations 5000 --quiet --no_render


# ----------------------------------------------------------------------
# EVALUACIÓN DEL MODELO
# ----------------------------------------------------------------------

# === Evaluar sin entrenar (usar modelo ya guardado si existe) ===
# Nota: actualmente el script no carga modelos guardados, evalua el actual
python train_dql.py --evaluate --episodes 10 --iterations 5000 --chain_size 10

# === Evaluación con epsilon custom (exploración vs explotación) ===
# epsilon=0 = explotación pura (solo mejores acciones)
# epsilon=0.1 = 10% exploración
python train_dql.py --evaluate --episodes 20 --iterations 5000 --eval_epsilon 0.0

# === Evaluación con exploración ligera ===
python train_dql.py --evaluate --episodes 15 --iterations 5000 --eval_epsilon 0.1


# ----------------------------------------------------------------------
# GENERACIÓN DE IMÁGENES (GRÁFICOS)
# ----------------------------------------------------------------------

# === Los gráficos se generan automáticamente al final del entrenamiento ===
# Archivo: training_results.png

# === Forzar regenerar gráficos desde resultados guardados ===
# (Requiere modificar el código para cargar resultados previos)

# === Generar gráficos con matplotlib directamente ===
python3 -c "
import numpy as np
import matplotlib.pyplot as plt

# Cargar datos si tienes archivos guardados
# Ejemplo: rewards = np.load('rewards.npy')

fig, ax = plt.subplots(figsize=(10, 6))
ax.set_title('Resultados de Entrenamiento')
ax.set_xlabel('Episodio')
ax.set_ylabel('Recompensa')
ax.grid(True)
plt.savefig('custom_plot.png', dpi=150)
print('Gráfico guardado: custom_plot.png')
"


# ----------------------------------------------------------------------
# EJECUTAR DESDE OTRO DIRECTORIO
# ----------------------------------------------------------------------

# Entrenamiento desde cualquier ubicación
cd /home/sant/Documents/cb/cyberbattlesim && python train_dql.py --train --both --episodes 50 --iterations 5000


# ------------------------------------------------------------------
# NOTAS
# ------------------------------------------------------------------
# - Los resultados de entrenamiento se guardan en: training_results.png
# - El entorno por defecto es: CyberBattleChain-v0
# - Parametros clave:
#   --episodes: numero de episodios de entrenamiento
#   --iterations: pasos por episodio
#   --chain_size: tamaño del entorno (6-10 recomendado)
#   --gamma: factor de descuento (0.015 default)
#   --learning_rate: tasa de aprendizaje (0.01 default)