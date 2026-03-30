import torch
from torch.utils.data import DataLoader

from config import DEVICE, TRAIN_DIR
from dataset import CellInstancePatchDataset, collate_fn
from model import get_maskrcnn


def train_maskrcnn(epochs=15, batch_size=2, lr=1e-4, save_path="maskrcnn_detector.pth"):
    dataset = CellInstancePatchDataset(TRAIN_DIR, patch_size=512, augment=True)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn,
    )

    model = get_maskrcnn(num_classes=5).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    print("Model ready on", DEVICE)

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        for images, targets in loader:
            images = [img.to(DEVICE) for img in images]

            gpu_targets = []
            for t in targets:
                gpu_t = {k: v.to(DEVICE) for k, v in t.items()}
                gpu_targets.append(gpu_t)

            loss_dict = model(images, gpu_targets)
            loss = sum(loss_dict.values())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(loader)
        print(f"Epoch {epoch + 1} loss={avg_loss:.4f}")

    torch.save(model.state_dict(), save_path)
    print(f"Saved {save_path}")


if __name__ == "__main__":
    train_maskrcnn()