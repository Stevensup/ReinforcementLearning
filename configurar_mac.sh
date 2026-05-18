#!/bin/bash
# setup.sh - Ejecutar con: bash setup.sh

echo "🛠️  Iniciando configuración estándar..."

# 1. Crear ambiente virtual
python3 -m venv .venv
source .venv/bin/activate

# 2. Actualizar herramientas base
pip install --upgrade --break-system-packages pip setuptools wheel

# 3. La dependencia "manual" que fallaba + dependencias de ML
pip install --break-system-packages asciichartpy torch torchvision torchaudio pandas

# 4. INSTALACIÓN CRÍTICA: Modo editable para que el módulo sea visible
if [ -f "setup.py" ]; then
	pip install --break-system-packages -e .
else
	echo "⚠️ No se encontró setup.py, instalando dependencias desde requirements.txt"
	pip install --break-system-packages -r requirements.txt
fi

echo "✅ Entorno listo. Actívalo con: source .venv/bin/activate"
