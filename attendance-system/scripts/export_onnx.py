"""Export PyTorch MobileNetV3-Small face embedder and MobileNetV3-Small + LSTM liveness model to ONNX."""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import IMAGE_SIZE, LIVENESS_CHECKPOINT_PATH, MODELS_DIR, SEQUENCE_LENGTH
from app.models.liveness_model import MobileNetV3LSTM


class FaceEmbedderWrapper(torch.nn.Module):
    def __init__(self, backbone: torch.nn.Module):
        super().__init__()
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def export_models(checkpoint_path: Path = LIVENESS_CHECKPOINT_PATH, out_dir: Path = MODELS_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    model = MobileNetV3LSTM(
        pretrained=True,
        lstm_hidden_size=256,
        lstm_num_layers=1,
        bidirectional=False,
        dropout=0.3,
        num_classes=2,
        freeze_backbone=True,
    )
    if checkpoint_path.exists() and checkpoint_path.is_file():
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if isinstance(payload, dict) and "state_dict" in payload:
            state = payload["state_dict"]
        elif isinstance(payload, dict) and "model_state_dict" in payload:
            state = payload["model_state_dict"]
        else:
            state = payload
        model.load_state_dict(state, strict=True)
        print(f"Loaded trained checkpoint: {checkpoint_path}")
    else:
        print("No trained .pt checkpoint found; exporting ImageNet-pretrained backbone + initialized LSTM.")

    model.eval()

    # 1. Face embedder ([B, 3, 224, 224] -> [B, 576])
    embedder = FaceEmbedderWrapper(model.backbone).eval()
    emb_path = out_dir / "face_embedder.onnx"
    dummy_img = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    torch.onnx.export(
        embedder,
        dummy_img,
        str(emb_path),
        input_names=["image"],
        output_names=["embedding"],
        dynamic_axes={"image": {0: "batch"}, "embedding": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    print(f"Exported {emb_path} ({emb_path.stat().st_size / 1e6:.2f} MB)")

    # 2. Spatio-temporal iris liveness ([1, 16, 3, 224, 224] -> [1, 2])
    live_path = out_dir / "mobilenetv3_lstm.onnx"
    dummy_seq = torch.randn(1, SEQUENCE_LENGTH, 3, IMAGE_SIZE, IMAGE_SIZE)
    torch.onnx.export(
        model,
        dummy_seq,
        str(live_path),
        input_names=["sequence"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )
    print(f"Exported {live_path} ({live_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    export_models()
