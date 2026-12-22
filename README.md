<p align="center">
  <img src="../2_Vision/imgs/banner_0.png" alt="Piscine Deep Learning — 2 · Vision" width="100%">
</p>

> **Resumen:** enseñamos a una red a ver con convoluciones, pooling y modelos
> de clasificación de imágenes.

**Versión:** 1.0  
**Estado:** 🧪 Beta Testing  
**Autor:** sternero · 42 Málaga

<a id="arriba"></a>

## 🧭 Índice

- [🧭 Índice](#-índice)
- [🔎 Subject audit / Auditoría del subject](#-subject-audit--auditoría-del-subject)
- [📖 Prólogo](#-prólogo)
- [📋 Reglas generales](#-reglas-generales)
- [🏋️ Ejercicios](#️-ejercicios)
  - [Exercise 00 — Load images](#exercise-00--load-images)
  - [Exercise 01 — Convolution and pooling](#exercise-01--convolution-and-pooling)
  - [Exercise 02 — Build a CNN](#exercise-02--build-a-cnn)
  - [Exercise 03 — Evaluate](#exercise-03--evaluate)
  - [Exercise 04 — Transfer learning](#exercise-04--transfer-learning)
- [🧪 Comprobación local](#-comprobación-local)

**Ruta:** [← Networks](../1_Networks/README.md) ·
[🏠 Índice de la piscine](../README.md) · [Sequences →](../3_Sequences/README.md)

---

## 🔎 Subject audit / Auditoría del subject

| Página | Ejercicio | Hallazgo | Corrección propuesta | Confianza |
|---|---|---|---|---|
| — | — | No hemos encontrado erratas, incoherencias o errores confirmados en el subject revisado. | — | Alta |

⬆️ [Volver arriba](#arriba)

---

## 📖 Prólogo

Una red fully connected trata una imagen como una lista plana de píxeles y
pierde la relación entre píxeles cercanos. Una **convolución** aprende patrones
locales como bordes y texturas; el **pooling** reduce el tamaño espacial de
las representaciones.

En esta parte cargamos FashionMNIST, comprobamos las formas que producen las
capas, entrenamos una red neuronal convolucional (CNN), analizamos sus errores
con una matriz de confusión y reutilizamos una red preentrenada mediante
**transfer learning**.

---

## 📋 Reglas generales

- **Python ≥ 3.10**.
- Librerías autorizadas: **PyTorch (`torch`)**, **torchvision** y
  **matplotlib** solo si se pide un gráfico. No usamos NumPy ni scikit-learn.
- Los imports deben ser explícitos; no usamos `from torch import *`.
- No se permiten variables globales. Las funciones tienen documentación y
  cada programa contiene un `main()`.
- Cada `main()` fija `torch.manual_seed(42)` para reproducibilidad.
- Los datasets y pesos preentrenados se descargan con torchvision; es
  recomendable descargarlos antes de la defensa.
- **By Odin, by Thor! Use your brain!!!**

---

## 🏋️ Ejercicios

### Exercise 00 — Load images

| Campo | Valor |
|---|---|
| **Directorio** | `ex00/` |
| **Archivo a entregar** | `load_images.py` |
| **Autorizado** | `torch`, `torchvision`, `matplotlib` |

Cargamos FashionMNIST con `torchvision.datasets`, convertimos las imágenes a
tensores con `ToTensor` e imprimimos el tamaño de train y test, la forma de una
imagen y el número de clases. La primera ejecución descarga los datos en
`./data`.

```text
Training samples: 60000
Test samples: 10000
Image shape: torch.Size([1, 28, 28])
Number of classes: 10
```

- [🔍 Recorrido del ejercicio](ex00/README.md)
- [🐍 Guía de Python](Python.md#funciones-y-retornos)
- [🔥 Guía de PyTorch](PyTorch.md#datasets-y-transformaciones)
- [📜 Código](ex00/load_images.py)

---

### Exercise 01 — Convolution and pooling

| Campo | Valor |
|---|---|
| **Directorio** | `ex01/` |
| **Archivo a entregar** | `convolution.py` |
| **Autorizado** | `torch`, `torchvision`, `matplotlib` |

Tomamos una imagen FashionMNIST `[1, 28, 28]`, añadimos la dimensión batch y
aplicamos una convolución de cuatro canales con kernel 3×3 sin padding, seguida
de `MaxPool2d(2)`. Las formas esperadas son `[1, 1, 28, 28]`, `[1, 4, 26, 26]`
y `[1, 4, 13, 13]`.

- [🔍 Recorrido del ejercicio](ex01/README.md)
- [🐍 Guía de Python](Python.md#tuplas-y-formas)
- [🔥 Guía de PyTorch](PyTorch.md#convolución-y-pooling)
- [📜 Código](ex01/convolution.py)

---

### Exercise 02 — Build a CNN

| Campo | Valor |
|---|---|
| **Directorio** | `ex02/` |
| **Archivo a entregar** | `cnn.py` |
| **Autorizado** | `torch`, `torchvision` |

`CNN` contiene dos bloques convolución-ReLU-pooling y una cabeza fully
connected que produce diez logits. Entrenamos tres epochs con FashionMNIST y
medimos accuracy en el conjunto de test; la meta del subject es superar 0.85.

- [🔍 Recorrido del ejercicio](ex02/README.md)
- [🐍 Guía de Python](Python.md#clases-y-bucles)
- [🔥 Guía de PyTorch](PyTorch.md#cnn-y-entrenamiento)
- [📜 Código](ex02/cnn.py)

---

### Exercise 03 — Evaluate

| Campo | Valor |
|---|---|
| **Directorio** | `ex03/` |
| **Archivo a entregar** | `evaluate.py` |
| **Autorizado** | `torch`, `torchvision` |

Entrenamos una CNN y calculamos sobre test una matriz de confusión 10×10, la
accuracy de cada clase y la accuracy global. La matriz se construye con
operaciones de PyTorch, sin scikit-learn.

- [🔍 Recorrido del ejercicio](ex03/README.md)
- [🐍 Guía de Python](Python.md#acumulación-y-índices)
- [🔥 Guía de PyTorch](PyTorch.md#matriz-de-confusión)
- [📜 Código](ex03/evaluate.py)

---

### Exercise 04 — Transfer learning

| Campo | Valor |
|---|---|
| **Directorio** | `ex04/` |
| **Archivo a entregar** | `transfer.py` |
| **Autorizado** | `torch`, `torchvision` |

Cargamos ResNet18 con pesos ImageNet, congelamos los parámetros existentes y
reemplazamos su capa final para clasificar CIFAR-10. Entrenamos solo la nueva
cabeza con un subset de 3200 imágenes; se requieren descargas de datos y pesos.

- [🔍 Recorrido del ejercicio](ex04/README.md)
- [🐍 Guía de Python](Python.md#parámetros-y-selección)
- [🔥 Guía de PyTorch](PyTorch.md#transfer-learning)
- [📜 Código](ex04/transfer.py)

---

## 🧪 Comprobación local

Desde `2_Vision/`, ejecutamos las comprobaciones sintéticas:

```bash
./run_test.sh
```

El runner valida sintaxis, estilo, formas de la CNN y convolución, conteo de
la matriz de confusión y congelación de la cabeza preentrenada. Estas pruebas
no descargan datos. Para ejecutar los cinco ejemplos completos (y permitir la
descarga de datasets y pesos si hacen falta):

```bash
./run_test.sh --full
```

Los programas también pueden ejecutarse individualmente:

```bash
python3 ex00/load_images.py
python3 ex01/convolution.py
python3 ex02/cnn.py
python3 ex03/evaluate.py
python3 ex04/transfer.py
```

El entrenamiento integral puede tardar y requiere conexión la primera vez. El
runner básico no reemplaza estas ejecuciones ni la defensa del código.

---

⬆️ [Volver arriba](#arriba) ·
[← Networks](../1_Networks/README.md) ·
[🏠 Índice](../README.md) · [Sequences →](../3_Sequences/README.md)

<div align="center">

Piscine Pedago Deep Learning — Versión Beta — sternero — 42 Málaga

</div>
