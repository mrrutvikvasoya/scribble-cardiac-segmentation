"""One-round training and per-round visualisations.

Lives here (not in train.py) so the AL loop can import it without the
top-level entry point importing back from the AL loop.
"""

import torch
import torch.optim as optim

from utils.dataset import make_loader
from utils.losses import masked_dice_loss, partial_cross_entropy
from utils.metrics import evaluate_dice_per_class
from utils.paths import is_augmentation_enabled
from utils.visualization import save_training_curves


def train_one_round(model, train_paths, val_paths, cfg, checkpoint_path, round_idx):
    """Train one round; save the best (val-Dice) checkpoint."""
    device = torch.device(cfg["training"]["device"] if torch.cuda.is_available() else "cpu")
    epochs = cfg["training"]["epochs_per_round"]
    batch_size = cfg["training"]["batch_size"]
    lr = (cfg["training"]["finetune_learning_rate"]
          if round_idx > 0 else cfg["training"]["learning_rate"])
    num_classes = cfg["data"]["num_classes"]
    patience = cfg["training"].get("early_stopping_patience", 30)

    augment = is_augmentation_enabled(cfg)
    print(f"  lr={lr:.2e}  epochs={epochs}  batch={batch_size}  patience={patience}  augment={augment}")
    print(f"  checkpoint -> {checkpoint_path}")
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    train_loader = make_loader(train_paths, scribbled_only=True,
                               batch_size=batch_size, shuffle=True,
                               augment=augment)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # Floor the running best at the prior round's score so fine-tuning can
    # never silently overwrite a good checkpoint with a regression.
    if round_idx > 0:
        best_dice = evaluate_dice_per_class(model, val_paths, device, num_classes)["Mean"]
        print(f"  Starting val Dice (from prev checkpoint): {best_dice:.4f}")
        torch.save(model.state_dict(), checkpoint_path)
        best_saved = True
    else:
        best_dice = float("-inf")
        best_saved = False

    epochs_no_improve = 0
    losses, val_dices = [], []

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        for image, _, scribble in train_loader:
            image = image.to(device, non_blocking=True)
            scribble = scribble.to(device, non_blocking=True)

            optimizer.zero_grad()
            logits = model(image)
            loss = (partial_cross_entropy(logits, scribble)
                    + masked_dice_loss(logits, scribble, num_classes))
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        breakdown = evaluate_dice_per_class(model, val_paths, device, num_classes)
        val_dice = breakdown["Mean"]
        avg_loss = epoch_loss / max(n_batches, 1)
        losses.append(avg_loss)
        val_dices.append(val_dice)

        if not best_saved or val_dice > best_dice:
            best_dice = val_dice
            epochs_no_improve = 0
            torch.save(model.state_dict(), checkpoint_path)
            best_saved = True
        else:
            epochs_no_improve += 1

        if epoch == 1 or epoch % 10 == 0:
            print(f"  Round {round_idx}  Epoch {epoch:3d}/{epochs}  "
                  f"loss={avg_loss:.4f}  val_dice={val_dice:.4f}  best={best_dice:.4f}  "
                  f"RV={breakdown['RV']:.3f}  MYO={breakdown['MYO']:.3f}  LV={breakdown['LV']:.3f}")

        if epochs_no_improve >= patience:
            print(f"  Early stopping at epoch {epoch} (no improvement for {patience} epochs)")
            break

    if checkpoint_path.exists():
        model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    else:
        raise RuntimeError(f"No checkpoint was saved for round {round_idx}: {checkpoint_path}")

    print(f"Round {round_idx} done - best val Dice: {best_dice:.4f}\n")
    return best_dice, losses, val_dices


def run_visualizations(model, val_paths, pool_paths, cfg, device, round_idx,
                       vis_root, ckpt_dir, losses, val_dices):
    """Per-round lightweight visualisation pass.

    Saves only the training-curve PNG; per-round qualitative outputs (sample
    predictions, dice-breakdown bars, pool scribble overlays) are deliberately
    dropped to keep `visualization_*/` small. Per-class val Dice is still
    printed for the log. Curated qualitative figures for a handful of
    selected pool patients are written by the AL loop itself.
    """
    print(f"Generating visualizations for Round {round_idx} ...")

    ckpt = ckpt_dir / f"round{round_idx}_best.pth"
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))

    save_training_curves(losses, val_dices, round_idx, vis_root)

    breakdown = evaluate_dice_per_class(model, val_paths, device)
    print("  Per-class Dice: " + "  ".join(f"{k}={v:.3f}" for k, v in breakdown.items()))
