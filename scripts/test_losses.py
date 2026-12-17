import math
import torch
from src.losses import build_loss

def main():
    target = torch.tensor([[[[1.0, 0.0], [0.0, 0.0]]]])
    expected = {
        "dice": 0.5,
        "focal": 5 * math.log(2) / 32,
        "tversky": 1 - 1.5 / 2.3,
        "bce_dice": math.log(2) + 0.5,
    }

    for name, value in expected.items():
        criterion = build_loss({"train": {"loss": name}})
        logits = torch.zeros_like(target, requires_grad=True)

        loss = criterion(logits, target[:, 0])
        torch.testing.assert_close(loss, torch.tensor(value))
        loss.backward()
        assert torch.isfinite(logits.grad).all(), name
        assert logits.grad.abs().sum() > 0, name

        good_logits = (2 * target - 1) * 20
        assert criterion(good_logits, target) < criterion(-good_logits, target), name

        for mask in (target, torch.zeros_like(target)):
            extreme = torch.full_like(mask, -100, requires_grad=True)
            extreme_loss = criterion(extreme, mask)
            assert torch.isfinite(extreme_loss), name
            extreme_loss.backward()
            assert torch.isfinite(extreme.grad).all(), name

        batch_targets = torch.cat([target, torch.ones_like(target)], dim=0)
        batch_logits = torch.cat(
            [torch.zeros_like(target), torch.full_like(target, 2.0)], dim=0
        )
        batch_loss = criterion(batch_logits, batch_targets)
        expected_batch = 0.5 * (
            criterion(batch_logits[:1], batch_targets[:1])
            + criterion(batch_logits[1:], batch_targets[1:])
        )
        torch.testing.assert_close(batch_loss, expected_batch)

        print(f"{name}: {loss.item():.6f} OK")

if __name__ == "__main__":
    main()