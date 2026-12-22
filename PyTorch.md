# 🔥 PyTorch · Visión por computador

[🏠 Vision](README.md) · [🐍 Python](Python.md)

## Datasets y transformaciones

[`load_images.py`](ex00/load_images.py) usa `torchvision.datasets.FashionMNIST`
para obtener imágenes y etiquetas. `torchvision.transforms.ToTensor()` convierte
la imagen en un tensor de forma `[canales, alto, ancho]` y escala los píxeles.
El batch agrega una dimensión delante: `[batch, canales, alto, ancho]`.

## Convolución y pooling

[`convolution.py`](ex01/convolution.py) aplica `Conv2d(1, 4, kernel_size=3)`
sin padding. Para una entrada de 28×28, el tamaño espacial se calcula como
`28 - 3 + 1 = 26`. `MaxPool2d(2)` toma el máximo de cada bloque 2×2 y deja
13×13. Los cuatro filtros producen cuatro canales de salida.

## CNN y entrenamiento

[`CNN`](ex02/cnn.py) apila dos convoluciones. Con una imagen 28×28 y pooling
2×2 después de cada bloque, el mapa final tiene forma `[64, 7, 7]`; `Flatten`
lo transforma en 3136 características por imagen.

`CrossEntropyLoss` recibe logits y etiquetas enteras. En cada batch limpiamos
gradientes, hacemos el forward pass, calculamos la loss, ejecutamos
`backward()` y actualizamos con Adam. En evaluación usamos `model.eval()` y
`torch.no_grad()`.

## Matriz de confusión

[`confusion_matrix`](ex03/evaluate.py) cuenta cada combinación de clase real y
predicha. La fila `i` contiene las imágenes cuya clase real es `i`; la columna
`j` cuenta cuántas de ellas se predijeron como `j`. La diagonal contiene los
aciertos por clase.

La accuracy por clase divide cada valor diagonal por el total de su fila. Se
usa `clamp_min(1)` para que una clase sin ejemplos no provoque división por
cero.

## Transfer learning

[`transfer.py`](ex04/transfer.py) crea ResNet18 con pesos ImageNet. La
transformación asociada a esos pesos prepara CIFAR-10 con el tamaño y
normalización esperados por la red.

`replace_head` congela los parámetros preentrenados y cambia `fc` por una capa
de diez salidas. Solo se optimiza la nueva cabeza. En modo evaluación se
desactiva cualquier comportamiento específico del entrenamiento y no se
construye un grafo de gradientes.

---

[⬆️ Vision](README.md#arriba) ·
[🔍 Ejercicios](README.md#-ejercicios) ·
[🐍 Guía de Python](Python.md)
