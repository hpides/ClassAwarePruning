"""Accuracy, latency, model size and dense inference FLOPs."""

from math import prod
from statistics import mean
from time import perf_counter

import torch

from pruning import synchronize


@torch.no_grad()
def accuracy(model, loader, device, rows=None):
    model.eval()
    correct = total = 0
    for images, labels in loader:
        logits = model(images.to(device))
        target = labels.to(device)
        if rows is not None:
            target = rows[target]
        correct += (logits.argmax(1) == target).sum().item()
        total += len(labels)
    return 100 * correct / total


def onnx_predictor(model, example, device):
    import io

    import onnxruntime as ort

    buffer = io.BytesIO()
    torch.onnx.export(model, example, buffer, input_names=["images"], output_names=["logits"],
                      dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
                      opset_version=17, dynamo=False)
    provider = "CUDAExecutionProvider" if device.type == "cuda" else "CPUExecutionProvider"
    if provider not in ort.get_available_providers():
        raise ValueError(f"Install an ONNX Runtime build with {provider}.")
    providers = [provider]
    if device.type == "cuda":
        device_id = device.index if device.index is not None else torch.cuda.current_device()
        providers = [(provider, {"device_id": device_id})]
    session = ort.InferenceSession(buffer.getvalue(), providers=providers)

    def predict(images):
        return torch.from_numpy(session.run(["logits"], {"images": images.numpy()})[0])

    return predict


@torch.no_grad()
def evaluate(model, loader, device, classes, narrowed, warmup, with_onnx=False, *, expected_outputs=None):
    model.eval()
    predict = model
    if with_onnx:
        sample = loader.dataset[0][0].unsqueeze(0).to(device)
        predict = onnx_predictor(model, sample, device)
    prediction_device = torch.device("cpu") if with_onnx else device
    class_tensor = torch.tensor(classes, device=prediction_device)
    hits = torch.zeros(len(classes), dtype=torch.long, device=prediction_device)
    totals = torch.zeros_like(hits)
    batch_times, seen = [], 0
    for index, (images, labels) in enumerate(loader):
        images, labels = images.to(prediction_device), labels.to(prediction_device)
        if index == 0:
            for _ in range(warmup):
                predict(images)
        if not with_onnx:
            synchronize(device)
        start = perf_counter()
        predictions = predict(images)
        if not with_onnx:
            synchronize(device)
        batch_times.append(perf_counter() - start)
        if expected_outputs is not None and (
            predictions.shape != (len(images), expected_outputs) or not torch.isfinite(predictions).all()
        ):
            raise ValueError("The pruned model must produce finite logits with the expected shape.")
        target = labels if narrowed else class_tensor[labels]
        correct = predictions.argmax(1) == target
        hits.scatter_add_(0, labels, correct.long())
        totals.scatter_add_(0, labels, torch.ones_like(labels))
        seen += len(labels)
    per_class = {label: 100 * hit / total for label, hit, total in zip(classes, hits.tolist(), totals.tolist()) if total}
    return {
        "accuracy_pct": 100 * hits.sum().item() / seen,
        "macro_accuracy_pct": mean(per_class.values()),
        "class_accuracy_pct": per_class,
        "batch_latency_ms": 1000 * mean(batch_times),
        "sample_latency_ms": 1000 * sum(batch_times) / seen,
    }


class _SizeCounter:
    def __init__(self):
        self.size = 0

    def write(self, data):
        length = memoryview(data).nbytes
        self.size += length
        return length

    def flush(self):
        pass


def profile_model(model, example, count_flops):
    model.eval()
    result = {"parameters": sum(p.numel() for p in model.parameters())}
    counter = _SizeCounter()
    torch.save(model.state_dict(), counter)
    result["state_dict_bytes"] = counter.size
    if count_flops:
        from fvcore.nn import FlopCountAnalysis
        from fvcore.nn.jit_handles import get_shape

        def attention_flops(inputs, _outputs):
            query, key, value = (get_shape(tensor) for tensor in inputs[:3])
            return prod(query[:-1]) * key[-2] * (query[-1] + value[-1])

        # Force the trace through the scaled-dot-product attention operator.
        fastpath = torch.backends.mha.get_fastpath_enabled()
        torch.backends.mha.set_fastpath_enabled(False)
        try:
            with torch.no_grad():
                analysis = FlopCountAnalysis(model, example).unsupported_ops_warnings(False).uncalled_modules_warnings(False)
                analysis.set_op_handle("aten::scaled_dot_product_attention", attention_flops)
                result["flops"] = analysis.total()
                result["uncounted_ops"] = dict(analysis.unsupported_ops())
        finally:
            torch.backends.mha.set_fastpath_enabled(fastpath)
    return result
