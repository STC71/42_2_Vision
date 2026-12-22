# 🔍 Exercise 04 · Transfer learning

[🏠 Vision](../README.md#exercise-04--transfer-learning) ·
[🐍 Python](../Python.md#parámetros-y-selección) ·
[🔥 PyTorch](../PyTorch.md#transfer-learning)

## Objetivo

Reutilizar características de ResNet18 entrenada en ImageNet y aprender una
cabeza clasificadora nueva para las diez clases de CIFAR-10.

## Recorrido

[`transfer.py`](transfer.py) carga los pesos preentrenados, congela las capas
existentes y reemplaza `fc`. Utiliza un subset de 3200 imágenes para entrenar
la cabeza y 800 para validación. Solo los parámetros nuevos se actualizan.

```bash
python3 ex04/transfer.py
```

La primera ejecución descarga tanto CIFAR-10 como los pesos de ResNet18. El
programa necesita conexión y puede consumir bastante memoria y tiempo, sobre
todo en CPU.

## Comprueba que lo entiendes

- ¿Qué significa congelar el extractor?
- ¿Por qué la nueva capa tiene diez salidas?
- ¿Qué preparación de imagen espera el modelo preentrenado?

[⬆️ Volver a Vision](../README.md#arriba)
