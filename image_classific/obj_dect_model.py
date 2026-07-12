import os
import torch
import torch.optim as optim
import xml.etree.ElementTree as ET

from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import functional as F
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


voc_root = r"/media/russ/Shit/LLMTraining/VOC2012/VOC2012_train_val/VOC2012_train_val"
image_dir = os.path.join(voc_root, "JPEGImages")
anno_dir = os.path.join(voc_root, "Annotations")
split_dir = os.path.join(voc_root, "ImageSets", "Main")

train_split_file = os.path.join(split_dir, "train.txt")
val_split_file = os.path.join(split_dir, "val.txt")


num_epochs = 10
batch_size = 2
lr = 0.005
checkpoint_path = "/home/russ/Desktop/mlPlayground/training/obj_detect/obj_detect_last.pt"
best_checkpoint_path = "/home/russ/Desktop/mlPlayground/training/obj_detect/obj_detect_best.pt"

classes = [
    "__background__",
    "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor"
]
class_to_idx = {name: i for i, name in enumerate(classes)}
num_classes = len(classes)


class XMLObjectDetectionDataset(Dataset):
    def __init__(self, image_dir, anno_dir, split_file):
        self.image_dir = image_dir
        self.anno_dir = anno_dir

        with open(split_file, "r", encoding="utf-8") as f:
            self.image_ids = [line.strip() for line in f if line.strip()]

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]

        img_path = os.path.join(self.image_dir, image_id + ".jpg")
        xml_path = os.path.join(self.anno_dir, image_id + ".xml")

        img = Image.open(img_path).convert("RGB")

        tree = ET.parse(xml_path)
        root = tree.getroot()

        boxes = []
        labels = []
        iscrowd = []

        for obj in root.findall("object"):
            name = obj.find("name").text.strip()

            if name not in class_to_idx:
                continue

            difficult_tag = obj.find("difficult")
            difficult = int(difficult_tag.text) if difficult_tag is not None else 0

            bndbox = obj.find("bndbox")
            xmin = float(bndbox.find("xmin").text)
            ymin = float(bndbox.find("ymin").text)
            xmax = float(bndbox.find("xmax").text)
            ymax = float(bndbox.find("ymax").text)

            if xmax <= xmin or ymax <= ymin:
                continue

            boxes.append([xmin, ymin, xmax, ymax])
            labels.append(class_to_idx[name])
            iscrowd.append(difficult)

        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
            iscrowd = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.int64)
            iscrowd = torch.tensor(iscrowd, dtype=torch.int64)

        area = (
            (boxes[:, 2] - boxes[:, 0]) *
            (boxes[:, 3] - boxes[:, 1])
        ) if len(boxes) > 0 else torch.zeros((0,), dtype=torch.float32)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([idx]),
            "area": area,
            "iscrowd": iscrowd
        }

        img = F.to_tensor(img)
        return img, target


def collate_fn(batch):
    return tuple(zip(*batch))


def get_model(num_classes):
    model = fasterrcnn_resnet50_fpn(weights="DEFAULT")
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    running_loss = 0.0

    for images, targets in loader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())

        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        running_loss += losses.item()

    return running_loss / max(len(loader), 1)


@torch.no_grad()
def validate_one_epoch(model, loader, device):
    # TorchVision detection models return losses only in train() mode.
    # Using no_grad() prevents gradient updates during validation.
    model.train()

    running_loss = 0.0

    for images, targets in loader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())
        running_loss += losses.item()

    return running_loss / max(len(loader), 1)


def main():
    train_dataset = XMLObjectDetectionDataset(image_dir, anno_dir, train_split_file)
    val_dataset = XMLObjectDetectionDataset(image_dir, anno_dir, val_split_file)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    model = get_model(num_classes)
    model.to(device)

    optimizer = optim.SGD(
        model.parameters(),
        lr=lr,
        momentum=0.9,
        weight_decay=0.0005
    )

    best_val_loss = float("inf")

    for epoch in range(num_epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_loss = validate_one_epoch(model, val_loader, device)

        print(
            f"Epoch {epoch + 1}/{num_epochs} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f}"
        )

        checkpoint = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "classes": classes,
        }

        torch.save(checkpoint, checkpoint_path)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(checkpoint, best_checkpoint_path)
            print(f"Saved best model to {best_checkpoint_path}")

    print("Training complete.")


def testImage():
    output_path = "test_output.jpg"
    image_path = "/home/russ/DSC_7300.JPG"
    score_threshold = 0.8
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    ckpt_classes = checkpoint.get("classes", classes)

    model = get_model(len(ckpt_classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    image = Image.open(image_path).convert("RGB")
    image_tensor = F.to_tensor(image).to(device)

    with torch.no_grad():
        prediction = model([image_tensor])[0]

    boxes = prediction["boxes"].cpu()
    labels = prediction["labels"].cpu()
    scores = prediction["scores"].cpu()

    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("/home/russ/Downloads/times-new-roman/times.ttf", size=50)
    for box, label, score in zip(boxes, labels, scores):
        if score < score_threshold:
            continue

        x1, y1, x2, y2 = box.tolist()
        class_name = ckpt_classes[label.item()]
        text = f"{class_name}: {score:.2f}"

        draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
        draw.text((x1 + 15, max(0, y1 + 15)), text, fill="red", font=font)

        print(text, [round(v, 1) for v in box.tolist()])

    image.save(output_path)
    print("Saved:", output_path)
    
if __name__ == "__main__":
    testImage()