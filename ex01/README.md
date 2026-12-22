# 🔍 Exercise 01 · Convolution and pooling

[🏠 Vision](../README.md#exercise-01--convolution-and-pooling) ·
[🐍 Python](../Python.md#tuplas-y-formas) ·
[🔥 PyTorch](../PyTorch.md#convolución-y-pooling)

## Objetivo

Predecir y mostrar el cambio de forma tras una convolución 2D y una operación
de max-pooling.

## Recorrido

[`convolution_shapes`](convolution.py) recibe una imagen `[1, 28, 28]`, la
convierte en un batch `[1, 1, 28, 28]` y devuelve las formas intermedias. Una
convolución 3×3 sin padding reduce alto y ancho en dos; el pooling 2×2 reduce
26×26 a 13×13.

```bash
python3 ex01/convolution.py
```

## Comprueba que lo entiendes

- ¿Qué representa cada una de las cuatro dimensiones del batch?
- ¿Por qué un kernel 3×3 sin padding no conserva 28×28?
- ¿Qué valor conserva max-pooling en cada ventana?

[⬆️ Volver a Vision](../README.md#arriba)
