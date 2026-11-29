
import numpy as np
import torch
import matplotlib.pyplot as plt

def explain_ecg(model, signal, class_index):
    model.eval()
    x = torch.tensor(
        np.asarray(signal, dtype=np.float32)
    ).unsqueeze(0).requires_grad_(True)

    with torch.enable_grad():
        features = model.features(x)
        logits = model.head(features)

        feature_grad, input_grad = torch.autograd.grad(
            logits[0, class_index],
            (features, x)
        )

        weights = feature_grad.mean(dim=2, keepdim=True)
        cam = torch.relu(
            (weights * features).sum(dim=1)
        )

        cam = torch.nn.functional.interpolate(
            cam.unsqueeze(1),
            size=1000,
            mode="linear",
            align_corners=False
        ).flatten()

        cam = cam.detach().cpu().numpy()
        cam = cam / max(float(cam.max()), 1e-12)

        attribution = (
            input_grad.abs().mean(dim=2)
            .detach().cpu().numpy()[0]
        )

        attribution = attribution / max(
            float(attribution.sum()), 1e-12
        )

    return cam, attribution


def plot_explanation(signal, cam, attribution, leads, target):
    t = np.arange(1000) / 100

    fig, axes = plt.subplots(
        2, 1, figsize=(12, 6)
    )

    axes[0].plot(
        t, signal[1], color="#2563eb", linewidth=0.8
    )

    for i in range(0, 1000, 10):
        axes[0].axvspan(
            i / 100, (i + 10) / 100,
            color="red",
            alpha=float(cam[i]) * 0.35
        )

    axes[0].set_title(
        "Temporal Grad-CAM: " + target
    )
    axes[0].set_xlabel("Time (seconds)")
    axes[0].set_ylabel("Normalized Lead II")

    axes[1].bar(
        leads, attribution * 100,
        color="#0d9488"
    )
    axes[1].set_title("Relative input-gradient sensitivity")
    axes[1].set_ylabel("Relative sensitivity (%)")

    fig.tight_layout()
    return fig
