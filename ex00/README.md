# 🔍 Exercise 00 · Load images

[🏠 Vision](../README.md#exercise-00--load-images) ·
[🐍 Python](../Python.md#funciones-y-retornos) ·
[🔥 PyTorch](../PyTorch.md#datasets-y-transformaciones)

## Objetivo

Cargar FashionMNIST, transformar una imagen a tensor e inspeccionar el tamaño
de los conjuntos, la forma de la imagen y el número de clases.

## Recorrido

[`load_images.py`](load_images.py) crea datasets de entrenamiento y test. La
primera llamada usa `download=True`, por lo que necesita conexión si los datos
aún no están en `./data`.

```bash
python3 ex00/load_images.py
```

Una imagen es un tensor de forma `[1, 28, 28]`: un canal, alto 28 y ancho 28.

## Comprueba que lo entiendes

- ¿Por qué las imágenes tienen un canal y no tres?
- ¿Qué diferencia hay entre el número de muestras y el de clases?
- ¿Qué transforma `ToTensor`?

[⬆️ Volver a Vision](../README.md#arriba)
