"""Packed ONNX runtime for cl-nagoya/ruri-v3-30m."""

__all__ = ["PackedModernBertEncoder", "export_packed_onnx"]


def __getattr__(name):
    if name == "PackedModernBertEncoder":
        from .fast import PackedModernBertEncoder

        return PackedModernBertEncoder
    if name == "export_packed_onnx":
        from .fast import export_packed_onnx

        return export_packed_onnx
    raise AttributeError(name)
