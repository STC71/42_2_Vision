# 🔍 Exercise 02 · Build a CNN

[🏠 Vision](../README.md#exercise-02--build-a-cnn) ·
[🐍 Python](../Python.md#clases-y-bucles) ·
[🔥 PyTorch](../PyTorch.md#cnn-y-entrenamiento)

## Objetivo

Construir y entrenar una CNN con dos bloques convolucionales para reconocer
las diez categorías de FashionMNIST.

## Recorrido

[`CNN`](cnn.py) reduce las imágenes 28×28 a mapas 7×7, aplana sus 64 canales y
devuelve diez logits. El programa entrena tres epochs con Adam y calcula la
accuracy del conjunto de test.

```bash
python3 ex02/cnn.py
```

La primera ejecución descarga FashionMNIST. El enunciado espera accuracy de
test superior a 0.85; el resultado depende del hardware, versión y
configuración del entorno.

## Comprueba que lo entiendes

- ¿Por qué una CNN conserva la estructura espacial al inicio?
- ¿Cuántas características recibe la primera capa fully connected?
- ¿Qué son los logits y por qué la loss recibe logits directamente?

[⬆️ Volver a Vision](../README.md#arriba)
