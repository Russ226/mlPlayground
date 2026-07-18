from pathlib import Path
import os
from PIL import Image
import random
import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import functional as F
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from PIL import Image, ImageDraw, ImageFont
from huggingface_hub import login
from datasets import load_dataset


HF_READ_TOKEN = os.environ.get("HF_READ_TOKEN")
if HF_READ_TOKEN is None:
    raise RuntimeError(
        "HF_READ_TOKEN environment variable not set. "
        "Set it in your shell (export HF_READ_TOKEN=hf_...) or in a .env file."
    )

login(token=HF_READ_TOKEN)

HF_DATASET = "jxu124/objects365"

BATCH_SIZE = 4
NUM_EPOCHS = 40
LR = 0.01
NUM_WORKERS = 0
num_classes = 81

last_checkpoint_path = "/home/russ/Desktop/mlPlayground/training/obj_detect/obj_detect_last.pt"
best_checkpoint_path = "/home/russ/Desktop/mlPlayground/training/obj_detect/obj_detect_best.pt"
def collate_fn(batch):
    return tuple(zip(*batch))


class HfCocoDataset(Dataset):
    def __init__(self, hf_split, train=True):
        self.ds = hf_split
        self.train = train  

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        sample = self.ds[idx]

        image = sample["image"].convert("RGB")
        objects = sample["objects"]

        boxes = []
        labels = []
        iscrowd = [0] * len(objects["bbox"])  # no explicit iscrowd field in the schema you printed

        for bbox, cat_id in zip(objects["bbox"], objects["category"]):
            x, y, w, h = bbox
            x1 = float(x)
            y1 = float(y)
            x2 = float(x + w)
            y2 = float(y + h)

            if x2 <= x1 or y2 <= y1:
                continue

            boxes.append([x1, y1, x2, y2])
            labels.append(int(cat_id) + 1)  # background = 0

        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
            iscrowd = torch.zeros((0,), dtype=torch.int64)
            area = torch.zeros((0,), dtype=torch.float32)
        else:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.int64)
            iscrowd = torch.tensor(iscrowd[:len(boxes)], dtype=torch.int64)
            area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([sample["image_id"]]),
            "area": area,
            "iscrowd": iscrowd,
        }

        if self.train and random.random() < 0.5:
            width = image.width
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            if len(boxes) > 0:
                boxes = target["boxes"].clone()
                boxes[:, [0, 2]] = width - boxes[:, [2, 0]]
                target["boxes"] = boxes

        image = F.to_tensor(image)
        return image, target


def build_category_mapping(train_hf):
    cat_ids = set()
    for sample in train_hf:
        for ann in sample["anns_info"]:
            cat_ids.add(int(ann["category_id"]))
    cat_ids = sorted(cat_ids)
    return {cat_id: i + 1 for i, cat_id in enumerate(cat_ids)}

def extract_classes_from_COCO(hf_split):
    id_to_name = {}

    for sample in hf_split:
        for ann in sample["anns_info"]:
            cat_id = int(ann["category_id"])
            cat_name = ann["category"].strip()
            id_to_name[cat_id] = cat_name

    max_id = max(id_to_name.keys())
    classes = ["__background__"] + [None] * max_id

    for cat_id, cat_name in id_to_name.items():
        classes[cat_id] = cat_name

    return classes, id_to_name

def get_coco_classes(hf_split):
    names = hf_split.features["objects"]["category"].feature.names
    return ["__background__"] + list(names)

def get_model(num_classes, trainable_backbone_layers=3,
              box_score_thresh=0.05, box_nms_thresh=0.3, box_detections_per_img=100):
    model = fasterrcnn_resnet50_fpn(
        weights="DEFAULT",
        trainable_backbone_layers=trainable_backbone_layers,
        box_score_thresh=box_score_thresh,   # keep low during training/eval, filter later yourself
        box_nms_thresh=box_nms_thresh,       # lower = more aggressive duplicate removal (IoU threshold)
        box_detections_per_img=box_detections_per_img,
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0

    for images, targets in loader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())

        optimizer.zero_grad()
        losses.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  
        optimizer.step()

        total_loss += losses.item()

    return total_loss / max(len(loader), 1)


def validate_one_epoch(model, loader, device):
    model.eval()
    total_loss = 0.0

    for images, targets in loader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        model.train()
        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())
        total_loss += losses.item()
        model.eval()

    return total_loss / max(len(loader), 1)

def evaluate_detections(model, loader, device, score_threshold=0.5):
    model.eval()
    metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox")
    metric.to(device)

    with torch.no_grad():
        for images, targets in loader:
            images = [img.to(device) for img in images]
            outputs = model(images)

            preds = []
            for out in outputs:
                keep = out["scores"] >= score_threshold
                preds.append({
                    "boxes": out["boxes"][keep],
                    "scores": out["scores"][keep],
                    "labels": out["labels"][keep],
                })

            gts = [{
                "boxes": t["boxes"].to(device),
                "labels": t["labels"].to(device),
            } for t in targets]

            metric.update(preds, gts)

    results = metric.compute()
    print(f"mAP: {results['map']:.4f}, mAP@0.5: {results['map_50']:.4f}, "f"mAR@100: {results['mar_100']:.4f}")
    return results

def main():
    train_hf = load_dataset("detection-datasets/coco", split="train")
    val_hf = load_dataset("detection-datasets/coco", split="val")

    train_dataset = HfCocoDataset(train_hf, train=True)
    val_dataset = HfCocoDataset(val_hf, train=False)

    classes = get_coco_classes(train_hf)
    num_classes = len(classes)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = get_coco_classes(train_hf)
    num_classes = len(classes)

    model = get_model(num_classes=num_classes).to(device)
    optimizer = optim.SGD(model.parameters(), lr=LR, momentum=0.9, weight_decay=0.0005)


    checkpoint_path = Path(last_checkpoint_path)
    checkpoint = None
    start_epoch = 0
    best_val_loss = float("inf")

    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.1)

    if checkpoint_path.is_file():
        print("found checkpoint")
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = checkpoint.get("epoch", 0)
        best_val_loss = checkpoint.get("best_val_loss", float("inf"))

    remaining_epochs = NUM_EPOCHS - start_epoch
    print(f"{remaining_epochs} epochs to go")

    for epoch in range(start_epoch, NUM_EPOCHS):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_loss = validate_one_epoch(model, val_loader, device)
        evaluate_detections(model, val_loader, device, score_threshold=0.5)
        print(f"Epoch {epoch + 1}/{NUM_EPOCHS} train={train_loss:.4f} val={val_loss:.4f}")
        scheduler.step()
        checkpoint = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "classes": classes,
            "num_classes": num_classes
        }

        torch.save(checkpoint, last_checkpoint_path)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(checkpoint, best_checkpoint_path)
            print(f"Saved best model to {best_checkpoint_path}")

def testImage():
    output_path = "test_output.jpg"
    image_path = "/home/russ/DSC_7300.JPG"
    score_threshold = 0.5
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    checkpoint = torch.load(best_checkpoint_path, map_location=device)
    ckpt_classes = checkpoint["classes"]

    model = get_model(checkpoint["num_classes"])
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


def test():
    print("loading train split...")
    train_hf = load_dataset("detection-datasets/coco", split="train[:5000]")
    print("train loaded:", len(train_hf))

    print("loading val split...")
    val_hf = load_dataset("detection-datasets/coco", split="val[:2000]")
    print("val loaded:", len(val_hf))

    print("building datasets...")
    train_dataset = HfCocoDataset(train_hf)
    val_dataset = HfCocoDataset(val_hf)

    print("extracting classes...")
    classes = get_coco_classes(train_hf)
    num_classes = len(classes)
    print("num_classes:", num_classes)

    print("building loaders...")
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, collate_fn=collate_fn)

    print("building model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_model(num_classes=num_classes).to(device)
    print("model ready on", device)

    print("trying one batch...")
    images, targets = next(iter(train_loader))
    print("got first batch:", len(images))



if __name__ == "__main__":
    main()
    testImage()