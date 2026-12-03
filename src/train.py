"""U-Net 陰影圖模型訓練、smoke 檢查與 epoch 邊界續跑。"""
from __future__ import annotations
import argparse
import csv
import math
import os
from pathlib import Path
import random
import shutil
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from src.common import ROOT, load_rgb, load_yaml, provenance, rdd_root, sha256_file, write_json
from src.models.unet_shadow import ShadowUNet, correct_tensor

FIXED = dict(encoder_name="resnet34", encoder_weights="imagenet", in_channels=3, classes=3,
             width=342, height=256, padded_width=352, batch_size=16, learning_rate=3e-4,
             epochs=40, seed=0, optimizer="Adam", loss="L1", augment_horizontal_flip=True,
             augment_vertical_flip=True, mixed_precision=True, num_workers=0)


def seed_all(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def read_rows(manifest, root):
    manifest, root = Path(manifest), Path(root).resolve()
    if manifest.name not in {"train.csv", "val.csv", "dev200.csv"}:
        raise ValueError("訓練僅接受 train、val 與 dev200 manifest")
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or any(set(row) != {"name", "img", "gt"} for row in rows):
        raise ValueError("manifest 為空或欄位不符")
    names = [row["name"] for row in rows]
    if names != sorted(set(names)):
        raise ValueError("manifest 必須依唯一檔名字典序排列")
    for row in rows:
        for field in ("img", "gt"):
            relative = Path(row[field])
            if relative.is_absolute() or len(relative.parts) != 3 or relative.parts[:2] != ("train", field) or relative.name != row["name"]:
                raise ValueError("訓練資料路徑必須位於 train/img 或 train/gt")
            path = (root / relative).resolve()
            if not path.is_relative_to((root / "train" / field).resolve()) or not path.is_file():
                raise ValueError(f"訓練影像不存在或路徑不符：{row['name']}")
    return rows


def prepare_pair(image, target, horizontal=False, vertical=False):
    pair = []
    for value in (image, target):
        low = cv2.resize(value.astype(np.float32) / np.float32(255), (342, 256), interpolation=cv2.INTER_AREA)
        if horizontal:
            low = low[:, ::-1]
        if vertical:
            low = low[::-1]
        padded = cv2.copyMakeBorder(low, 0, 0, 0, 10, cv2.BORDER_REFLECT_101)
        pair.append(torch.from_numpy(np.ascontiguousarray(padded.transpose(2, 0, 1))))
    return tuple(pair)


class PairedDataset(Dataset):
    def __init__(self, rows, root, augment=False):
        self.rows, self.root, self.augment = rows, Path(root), augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image, target = load_rgb(self.root / row["img"]), load_rgb(self.root / row["gt"])
        if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 1 or target.shape != image.shape:
            raise ValueError(f"RDD 影像尺寸不符：{row['name']}")
        horizontal = self.augment and random.random() < 0.5
        vertical = self.augment and random.random() < 0.5
        return prepare_pair(image, target, horizontal, vertical)


def cropped_l1(output, target):
    return torch.mean(torch.abs(output[..., :256, :342] - target[..., :256, :342]))


def train_epoch(model, loader, optimizer, scaler, device, amp=False):
    model.train()
    loss_sum, count = 0.0, 0
    for x, target in loader:
        x, target = x.to(device), target.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp):
            shadow = model(x)
        loss = cropped_l1(correct_tensor(x, shadow), target)
        if not torch.isfinite(loss):
            raise RuntimeError("訓練 L1 出現非有限值")
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        loss_sum += loss.item() * len(x)
        count += len(x)
    return loss_sum / count


@torch.no_grad()
def evaluate_low(model, loader, device):
    model.eval()
    total_l1, total_psnr, total_original, count = 0.0, 0.0, 0.0, 0
    for x, target in loader:
        x, target = x.to(device), target.to(device)
        output = correct_tensor(x, model(x))[..., :256, :342]
        target, original = target[..., :256, :342], x[..., :256, :342]
        mse = (output.double() - target.double()).square().mean(dim=(1, 2, 3))
        original_mse = (original.double() - target.double()).square().mean(dim=(1, 2, 3))
        total_psnr += (-10 * torch.log10(mse)).sum().item()
        total_original += (-10 * torch.log10(original_mse)).sum().item()
        total_l1 += torch.abs(output - target).mean(dim=(1, 2, 3)).sum().item()
        count += len(x)
    result = dict(l1=total_l1 / count, mean_psnr=total_psnr / count,
                  original_mean_psnr=total_original / count, n=count)
    if not all(math.isfinite(result[key]) for key in ("l1", "mean_psnr", "original_mean_psnr")):
        raise RuntimeError("驗證指標非有限值，需檢查資料與輸出")
    return result


def capture_rng(generator):
    state = np.random.get_state()
    return dict(python=random.getstate(), numpy=(state[0], state[1].tolist(), state[2], state[3], state[4]),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                shuffle=generator.get_state())


def restore_rng(state, generator):
    random.setstate(state["python"])
    value = state["numpy"]
    np.random.set_state((value[0], np.array(value[1], dtype=np.uint32), value[2], value[3], value[4]))
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        torch.cuda.set_rng_state_all([item.cpu() for item in state["cuda"]])
    generator.set_state(state["shuffle"].cpu())


def atomic_checkpoint(path, value):
    path = Path(path)
    temporary = path.with_suffix(".part")
    torch.save(value, temporary)
    temporary.replace(path)


def save_checkpoint(path, model, optimizer, scaler, generator, **metadata):
    atomic_checkpoint(path, dict(model_state_dict=model.state_dict(), optimizer=optimizer.state_dict(),
                                 scaler=scaler.state_dict(), rng=capture_rng(generator), **metadata))


def restore_checkpoint(path, model, optimizer, scaler, generator):
    value = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(value["model_state_dict"])
    optimizer.load_state_dict(value["optimizer"])
    scaler.load_state_dict(value["scaler"])
    restore_rng(value["rng"], generator)
    return value


def code_hashes():
    return {str(path.relative_to(ROOT)).replace("\\", "/"): sha256_file(path)
            for path in (ROOT / "src/train.py", ROOT / "src/models/unet_shadow.py")}


def write_history(path, history):
    if history:
        with Path(path).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)


def make_loader(rows, root, augment=False, shuffle=False, generator=None):
    return DataLoader(PairedDataset(rows, root, augment), batch_size=16, shuffle=shuffle,
                      num_workers=0, generator=generator)


def run(args):
    import json
    config = load_yaml(args.config)
    if config != FIXED:
        raise ValueError("設定與預設訓練規格不符")
    mode = "smoke" if args.smoke else "formal"
    if args.resume and mode != "formal":
        raise ValueError("resume 僅用於正式訓練")
    if not args.run_id or Path(args.run_id).name != args.run_id or args.run_id in {".", ".."}:
        raise ValueError("run_id 必須為單一資料夾名稱")
    run_dir, result_dir = ROOT / "runs" / args.run_id, ROOT / "results/train" / args.run_id
    if run_dir.exists() and not args.resume:
        raise ValueError("run 已存在，禁止覆寫；中斷續跑請提供 --resume")
    if args.resume and not (run_dir / "last.pt").is_file():
        raise ValueError("找不到可續跑的 last.pt")
    manifests = ROOT / "data/manifests"
    train_path = manifests / ("dev200.csv" if args.smoke else "train.csv")
    val_path = manifests / "val.csv"
    rows = read_rows(train_path, args.rdd_root)
    if args.smoke:
        if len(rows) != 200:
            raise ValueError("smoke 需要完整 dev200 manifest")
        rows = rows[:50]
        val_rows = rows
    else:
        val_rows = read_rows(val_path, args.rdd_root)
        if len(val_rows) != 437:
            raise ValueError("需要完整驗證集")
        if set(row["name"] for row in rows) & set(row["name"] for row in val_rows):
            raise ValueError("訓練與驗證集有重疊")
    hashes = {train_path.name: sha256_file(train_path)}
    if not args.smoke:
        hashes[val_path.name] = sha256_file(val_path)
    metadata = {**provenance([args.config]), "manifest_sha256": hashes, "code_sha256": code_hashes(),
                "run_id": args.run_id, "mode": mode, "device": args.device}
    if mode == "formal":
        smoke = json.loads(Path(args.smoke_summary).read_text(encoding="utf-8"))
        if not smoke.get("passed") or smoke.get("config_sha256") != metadata["config_sha256"] or smoke.get("code_sha256") != metadata["code_sha256"]:
            raise ValueError("需先通過同一程式與設定的 smoke")
        if smoke.get("manifest_sha256", {}).get("dev200.csv") != sha256_file(manifests / "dev200.csv"):
            raise ValueError("smoke manifest 已變更")
    seed_all()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("目前無法使用 CUDA")
    generator = torch.Generator().manual_seed(0)
    loader = make_loader(rows, args.rdd_root, augment=mode != "smoke", shuffle=True, generator=generator)
    val_loader = make_loader(val_rows, args.rdd_root)
    model = ShadowUNet(encoder_weights=None if args.resume else "imagenet").to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    history, start_epoch, best_psnr, best_epoch = [], 0, -math.inf, 0
    if args.resume:
        old = restore_checkpoint(run_dir / "last.pt", model, optimizer, scaler, generator)
        for key in ("manifest_sha256", "config_sha256", "code_sha256", "device", "run_id"):
            if old["metadata"][key] != metadata[key]:
                raise ValueError(f"續跑來源不一致：{key}")
        history, start_epoch, best_psnr, best_epoch = old["history"], old["epoch"], old["best_psnr"], old["best_epoch"]
        if best_epoch > 0:
            shutil.copyfile(run_dir / f"best_epoch_{best_epoch:03d}.pt", run_dir / "best.pt")
        metadata = {**old["metadata"], "resume_commands": old["metadata"].get("resume_commands", []) + [metadata["command"]]}
    run_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.config, run_dir / "unet.yaml")
    shutil.copyfile(args.config, result_dir / "unet.yaml")
    write_json(result_dir / "provenance.json", metadata)
    if mode == "formal" and not args.resume:
        save_checkpoint(run_dir / "last.pt", model, optimizer, scaler, generator, epoch=0,
                        best_psnr=best_psnr, best_epoch=best_epoch, history=history, metadata=metadata)
    if mode == "smoke":
        before = evaluate_low(model, val_loader, device)["l1"]
        train_loss = train_epoch(model, loader, optimizer, scaler, device, amp)
        after = evaluate_low(model, val_loader, device)["l1"]
        passed = math.isfinite(before) and math.isfinite(after) and after < before
        atomic_checkpoint(run_dir / "smoke.pt", {"model_state_dict": model.state_dict()})
        result = {**metadata, "before_l1": before, "after_l1": after, "train_l1": train_loss,
                  "n": len(rows), "epochs": 1, "passed": passed,
                  "weights_sha256": sha256_file(run_dir / "smoke.pt")}
        write_json(result_dir / "smoke_summary.json", result)
        if not passed:
            raise RuntimeError("smoke 未通過：訓練後平均 L1 未下降")
        return result
    for epoch in range(start_epoch + 1, 41):
        started = time.perf_counter()
        train_loss = train_epoch(model, loader, optimizer, scaler, device, amp)
        validation = evaluate_low(model, val_loader, device)
        if validation["mean_psnr"] > best_psnr:
            best_psnr, best_epoch = validation["mean_psnr"], epoch
            atomic_checkpoint(run_dir / f"best_epoch_{epoch:03d}.pt", {"model_state_dict": model.state_dict(), "epoch": epoch})
        history.append(dict(epoch=epoch, train_l1=train_loss, val_l1=validation["l1"],
                            val_psnr=validation["mean_psnr"], original_psnr=validation["original_mean_psnr"],
                            seconds=time.perf_counter() - started))
        save_checkpoint(run_dir / "last.pt", model, optimizer, scaler, generator, epoch=epoch,
                        best_psnr=best_psnr, best_epoch=best_epoch, history=history, metadata=metadata)
        shutil.copyfile(run_dir / f"best_epoch_{best_epoch:03d}.pt", run_dir / "best.pt")
        write_history(run_dir / "train_log.csv", history)
        shutil.copyfile(run_dir / "train_log.csv", result_dir / "train_log.csv")
        selected = history[best_epoch - 1]
        summary = {**metadata, "completed_epochs": epoch, "best_epoch": best_epoch,
                   "best_val_psnr": best_psnr, "original_val_psnr": selected["original_psnr"],
                   "n": len(val_rows), "better_than_original": best_psnr > selected["original_psnr"],
                   "best_weights_sha256": sha256_file(run_dir / "best.pt")}
        write_json(run_dir / "val_summary.json", summary)
        write_json(result_dir / "val_summary.json", summary)
        print(f"epoch {epoch}/40，驗證 PSNR {validation['mean_psnr']:.2f}", flush=True)
    if start_epoch == 40:
        # 最後 checkpoint 後中斷時，只重建紀錄，不執行任何訓練。
        write_history(run_dir / "train_log.csv", history)
        shutil.copyfile(run_dir / "train_log.csv", result_dir / "train_log.csv")
        selected = history[best_epoch - 1]
        summary = {**metadata, "completed_epochs": start_epoch, "best_epoch": best_epoch,
                   "best_val_psnr": best_psnr, "original_val_psnr": selected["original_psnr"],
                   "n": len(val_rows), "better_than_original": best_psnr > selected["original_psnr"],
                   "best_weights_sha256": sha256_file(run_dir / "best.pt")}
        write_json(run_dir / "val_summary.json", summary)
        write_json(result_dir / "val_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description="訓練固定 U-Net 陰影圖模型")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/unet.yaml")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--rdd-root", type=Path, default=rdd_root())
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-summary", type=Path, default=ROOT / "results/train/smoke/smoke_summary.json")
    args = parser.parse_args()
    result = run(args)
    print(f"{result['mode']} 完成，紀錄：results/train/{args.run_id}")


if __name__ == "__main__":
    main()
