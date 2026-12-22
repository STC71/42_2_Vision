# 🐍 Python · Herramientas que usamos en Vision

[🏠 Vision](README.md) · [🔥 PyTorch](PyTorch.md)

## Funciones y retornos

[`load_datasets`](ex00/load_images.py) agrupa la preparación de los datos y
devuelve el par `(training, testing)`. `main()` recibe esos dos objetos y
extrae una imagen con `training[0]`. Una función ayuda a separar una tarea en
unidades pequeñas que también pueden probarse por separado.

## Tuplas y formas

[`convolution_shapes`](ex01/convolution.py) devuelve tres formas en una tupla.
Al escribir `input_shape, convolution_shape, pooling_shape = ...`, Python
desempaqueta sus tres posiciones en variables distintas. `image.unsqueeze(0)`
añade al principio una dimensión para el batch; no cambia los píxeles.

## Clases y bucles

[`CNN`](ex02/cnn.py) define un tipo de objeto que hereda de `torch.nn.Module`.
`__init__` configura sus capas y `forward` especifica cómo se conectan.

Un bucle `for epoch in range(3)` repite el entrenamiento tres veces sobre los
batches. El optimizador conserva el estado de los parámetros entre iteraciones;
no se crea un modelo nuevo al empezar cada epoch.

## Acumulación e índices

En [`evaluate.py`](ex03/evaluate.py), cada batch produce una pareja de vectores:
etiquetas reales y predicciones. Se guardan en listas y `torch.cat` los
concatena al terminar el recorrido.

La matriz de confusión codifica el par `(real, predicha)` como un índice plano.
Por ejemplo, con diez clases, el par `(2, 7)` se convierte en `2 * 10 + 7`.
Tras contar esos índices, `reshape(10, 10)` recupera las filas y columnas.

## Parámetros y selección

En [`replace_head`](ex04/transfer.py), recorremos los parámetros del modelo y
asignamos `requires_grad = False` para congelarlos. Después sustituimos la
capa `fc`: el módulo recién creado mantiene `requires_grad=True`, por lo que
sus parámetros son los que aprende el optimizador.

La expresión `model.fc.parameters()` selecciona solo esos parámetros. Así
evitamos pasar al optimizador el extractor preentrenado.

---

[⬆️ Vision](README.md#arriba) ·
[🔍 Ejercicios](README.md#-ejercicios) ·
[🔥 Guía de PyTorch](PyTorch.md)
