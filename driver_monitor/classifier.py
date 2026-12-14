"""Optional CNN experiment. Requires external training code and weights."""
import cv2


def load_classifier():
    import torch
    from PIL import Image

    from train import CHECKPOINT, build_model, build_transform

    model = build_model(False)
    model.load_state_dict(torch.load(CHECKPOINT, weights_only=True))
    model.eval()
    transform = build_transform()

    def predict(crop):
        image = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        with torch.inference_mode():
            return torch.sigmoid(model(transform(image).unsqueeze(0))).item()

    return predict
