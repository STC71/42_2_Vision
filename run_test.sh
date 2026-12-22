#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"
RUN_FLAKE8=1
RUN_FULL=0

for argument in "$@"; do
    case "$argument" in
        --no-flake8)
            RUN_FLAKE8=0
            ;;
        --full)
            RUN_FULL=1
            ;;
        -h|--help)
            printf 'Uso: ./run_test.sh [--no-flake8] [--full]\n'
            exit 0
            ;;
        *)
            printf 'Argumento desconocido: %s\n' "$argument" >&2
            exit 2
            ;;
    esac
done

cd "$ROOT"
export PYTHONDONTWRITEBYTECODE=1

"$PYTHON" -c 'import sys; sys.exit(sys.version_info < (3, 10))'
"$PYTHON" -c 'import torch; print(f"PyTorch {torch.__version__}")'
"$PYTHON" - <<'PY'
import pathlib

for source in pathlib.Path(".").glob("ex*/*.py"):
    compile(source.read_text(), str(source), "exec")
PY
printf '[OK] Python, PyTorch y sintaxis\n'

if [[ "$RUN_FLAKE8" -eq 1 ]]; then
    if "$PYTHON" -m flake8 --version >/dev/null 2>&1; then
        "$PYTHON" -m flake8 ex00 ex01 ex02 ex03 ex04
        printf '[OK] flake8\n'
    else
        printf '[AVISO] flake8 no está instalado; se omite el estilo.\n'
    fi
fi

"$PYTHON" - <<'PY'
import importlib.util
import pathlib
import torch


def load_module(path, name):
    """Carga un archivo Python por ruta para probar sus funciones."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


root = pathlib.Path(".")
convolution = load_module(
    root / "ex01/convolution.py", "vision_convolution"
)
shapes = convolution.convolution_shapes(torch.randn(1, 28, 28))
assert shapes == (
    torch.Size([1, 1, 28, 28]),
    torch.Size([1, 4, 26, 26]),
    torch.Size([1, 4, 13, 13]),
)
print("[OK] Exercise 01 · formas convolution y pooling")

cnn_module = load_module(root / "ex02/cnn.py", "vision_cnn")
model = cnn_module.CNN()
images = torch.randn(2, 1, 28, 28)
assert model(images).shape == torch.Size([2, 10])
dataset = torch.utils.data.TensorDataset(
    images, torch.tensor([1, 2], dtype=torch.long)
)
loader = torch.utils.data.DataLoader(dataset, batch_size=2)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
loss = cnn_module.train_epoch(
    model,
    loader,
    optimizer,
    torch.nn.CrossEntropyLoss(),
    torch.device("cpu"),
)
assert loss > 0
assert 0 <= cnn_module.evaluate(model, loader, torch.device("cpu")) <= 1
print("[OK] Exercise 02 · forward, train y evaluación sintéticos")

evaluation = load_module(
    root / "ex03/evaluate.py", "vision_evaluate"
)
targets = torch.tensor([0, 0, 1, 1, 2])
predictions = torch.tensor([0, 1, 1, 1, 0])
matrix = evaluation.confusion_matrix(targets, predictions, 3)
assert torch.equal(
    matrix,
    torch.tensor([[1, 1, 0], [0, 2, 0], [1, 0, 0]]),
)
accuracies = evaluation.per_class_accuracy(matrix)
assert torch.allclose(accuracies, torch.tensor([0.5, 1.0, 0.0]))
assert evaluation.CNN()(images).shape == torch.Size([2, 10])
print("[OK] Exercise 03 · matriz de confusión y accuracy por clase")

transfer = load_module(root / "ex04/transfer.py", "vision_transfer")


class ModelWithHead(torch.nn.Module):
    """Modelo pequeño que imita la cabeza fc de ResNet."""

    def __init__(self):
        """Crea un extractor y una cabeza lineal de prueba."""
        super().__init__()
        self.features = torch.nn.Linear(4, 8)
        self.fc = torch.nn.Linear(8, 1000)


transfer_model = transfer.replace_head(ModelWithHead(), 10)
assert transfer_model.fc.out_features == 10
assert all(
    not parameter.requires_grad
    for parameter in transfer_model.features.parameters()
)
assert all(
    parameter.requires_grad for parameter in transfer_model.fc.parameters()
)
print("[OK] Exercise 04 · extractor congelado y cabeza reemplazada")
PY

if [[ "$RUN_FULL" -eq 1 ]]; then
    if ! "$PYTHON" -c 'import torchvision' >/dev/null 2>&1; then
        printf '[ERROR] --full requiere torchvision instalado.\n' >&2
        exit 1
    fi
    for program in \
        ex00/load_images.py \
        ex01/convolution.py \
        ex02/cnn.py \
        ex03/evaluate.py \
        ex04/transfer.py; do
        printf '\n--- %s ---\n' "$program"
        "$PYTHON" "$program"
    done
else
    if "$PYTHON" -c 'import torchvision' >/dev/null 2>&1; then
        printf '[INFO] torchvision disponible; pruebas de descarga omitidas.\n'
    else
        printf '[AVISO] torchvision no está instalado; pruebas sintéticas OK.\n'
    fi
    printf 'Usa ./run_test.sh --full para ejecutar descargas y entrenamientos.\n'
fi
