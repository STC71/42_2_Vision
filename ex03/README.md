# 🔍 Exercise 03 · Evaluate

[🏠 Vision](../README.md#exercise-03--evaluate) ·
[🐍 Python](../Python.md#acumulación-y-índices) ·
[🔥 PyTorch](../PyTorch.md#matriz-de-confusión)

## Objetivo

Complementar la accuracy global con una matriz de confusión y la accuracy
individual de cada clase.

## Recorrido

[`confusion_matrix`](evaluate.py) agrupa las cuentas por clase real y
predicha usando `torch.bincount`. `per_class_accuracy` divide la diagonal por
el total de cada fila. El programa entrena la CNN y reporta estas métricas
para el conjunto de test.

```bash
python3 ex03/evaluate.py
```

Este ejercicio vuelve a entrenar el modelo para que sea autocontenido; la
matriz tiene forma `[10, 10]`.

## Comprueba que lo entiendes

- ¿Qué representa la diagonal?
- ¿Qué revela la accuracy por clase que no muestra la accuracy global?
- ¿Cómo se evita usar scikit-learn para el conteo?

[⬆️ Volver a Vision](../README.md#arriba)
