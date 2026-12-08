"""Iterative Model Soup during training across Deep CORAL, DANN, and DSAN methods.

For a given seed and transfer, initializes three models from the same source-only checkpoint
(one each for Deep CORAL, DANN, and DSAN). The three models can be merged after each epoch
or after every mini-batch; each merge uses an arithmetic or weighted state_dict average.

Examples:
    python run_iterative_soup.py --transfer PAMAP2_to_RealWorld --seeds 52
    python run_iterative_soup.py --transfer PAMAP2_to_RealWorld --seeds 52 --weights 0.5 0.3 0.2
    python run_iterative_soup.py --transfer PAMAP2_to_RealWorld --merge-frequency minibatch
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.training.experiments import TRANSFERS, Transfer
from src.training.train_transfer import ROOT
from src.training.utils import write_json
from uda.dann import DISCRIMINATOR_BETAS, DISCRIMINATOR_HIDDEN, DomainDiscriminator, GradientReversal, reversal_factor
from uda.data import check_output_dir, get_transfer, load_label_map, load_labeled, load_source_only_model, load_unlabeled, sha256
from uda import epoch_eval
from uda.evaluation import SPLITS, predict
from uda.runs import BASELINE, SEEDS, clean_commit, environment, is_complete, source_only_checkpoint, write_train_log
from uda.training import CyclicTargetSampler, extract_features, coral_loss
from uda.dsan import lmmd_loss

ADATIME = {
    "repository": "https://github.com/emadeldeen24/AdaTime",
    "commit": "2d9be6bd0542e150518afaf8aa0c6ea0823b4a3d",
    "description": "Iterative multi-method soup (Deep CORAL + DANN + DSAN), merged per epoch or mini-batch",
}

# Hyperparameters derived from individual method scripts
CORAL_WEIGHT = 4.23035475456397
CORAL_CE_WEIGHT = 0.1013209750429822

DANN_DOMAIN_WEIGHT = 2.943729820531079
DANN_CE_WEIGHT = 5.1390077646202

DSAN_LMMD_WEIGHT = 1.59
DSAN_CE_WEIGHT = 1.8744909939900247
DEFAULT_HYPERPARAMETERS = {
    "deep_coral": {"learning_rate": BASELINE["lr"], "source_ce_weight": CORAL_CE_WEIGHT,
                   "alignment_weight": CORAL_WEIGHT},
    "dann": {"learning_rate": BASELINE["lr"], "source_ce_weight": DANN_CE_WEIGHT,
             "alignment_weight": DANN_DOMAIN_WEIGHT},
    "dsan": {"learning_rate": BASELINE["lr"], "source_ce_weight": DSAN_CE_WEIGHT,
             "alignment_weight": DSAN_LMMD_WEIGHT},
}


def normalize_weights(weights: list[float]) -> list[float]:
    if len(weights) != 3 or any(not np.isfinite(weight) or weight < 0 for weight in weights):
        raise ValueError("Soup weights must be three finite non-negative values")
    total = sum(weights)
    if total <= 0:
        raise ValueError("At least one soup weight must be greater than zero")
    return [weight / total for weight in weights]


def weighted_average_state_dicts(states: list[dict], weights: list[float]) -> dict:
    """Compute a weighted average (soup) of a list of state_dicts."""
    weights = normalize_weights(weights)
    if not states or any(state.keys() != states[0].keys() for state in states):
        raise ValueError("Soup state_dicts must be non-empty and have the same keys")
    if len(states) != len(weights):
        raise ValueError("The number of soup states must match the number of weights")
    soup_state = {}
    for key in states[0].keys():
        val = states[0][key]
        if isinstance(val, torch.Tensor) and torch.is_floating_point(val):
            soup_state[key] = sum(state[key].float() * weight for state, weight in zip(states, weights)).to(val.dtype)
        elif isinstance(val, torch.Tensor) and not val.is_floating_point() and val.dtype in (torch.int32, torch.int64):
            soup_state[key] = states[0][key].clone()
        else:
            soup_state[key] = states[0][key].clone()
    return soup_state


def merge_models(models: list[torch.nn.Module], weights: list[float]) -> None:
    states = [{key: value.detach() for key, value in model.state_dict().items()} for model in models]
    soup_state = weighted_average_state_dicts(states, weights)
    for model in models:
        model.load_state_dict(soup_state, strict=True)


def train_minibatch_soup(
    models: list[torch.nn.Module],
    discriminator: DomainDiscriminator,
    optimizers: list[torch.optim.Optimizer],
    opt_disc: torch.optim.Optimizer,
    x_source: np.ndarray,
    y_source: np.ndarray,
    x_target: np.ndarray,
    hyperparameters: dict[str, dict[str, float]],
    weights: list[float],
    epochs: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> list[dict]:
    """Train all three ingredients in lockstep and re-soup after each set of mini-batch updates."""
    model_coral, model_dann, model_dsan = models
    opt_coral, opt_dann, opt_dsan = optimizers
    for model in models:
        model.train()
    discriminator.train()
    xs = torch.as_tensor(x_source, dtype=torch.float32, device=device)
    ys = torch.as_tensor(y_source, dtype=torch.long, device=device)
    xt = torch.as_tensor(x_target, dtype=torch.float32, device=device)
    source_generators = [torch.Generator().manual_seed(seed) for _ in models]
    target_samplers = [CyclicTargetSampler(len(xt), seed) for _ in models]
    num_batches = max(len(xs), len(xt)) // batch_size
    history = []

    for epoch in range(epochs):
        orders = [
            torch.randperm(len(xs), generator=generator).split(batch_size)
            for generator in source_generators
        ]
        losses = {"loss_coral": 0.0, "loss_dann": 0.0, "loss_dsan": 0.0}
        steps = 0
        for step, (order_coral, order_dann, order_dsan) in enumerate(zip(*orders)):
            index_coral = order_coral.to(device)
            target_index = target_samplers[0].take(len(order_coral)).to(device)
            coral_source = extract_features(model_coral, xs[index_coral])
            coral_ce = F.cross_entropy(model_coral.classifier(coral_source), ys[index_coral])
            coral_target = extract_features(model_coral, xt[target_index])
            coral_loss_value = coral_loss(coral_source, coral_target)
            coral_loss_total = (hyperparameters["deep_coral"]["source_ce_weight"] * coral_ce
                                + hyperparameters["deep_coral"]["alignment_weight"] * coral_loss_value)
            opt_coral.zero_grad()
            coral_loss_total.backward()
            opt_coral.step()

            index_dann = order_dann.to(device)
            target_index = target_samplers[1].take(len(order_dann)).to(device)
            dann_source = extract_features(model_dann, xs[index_dann])
            dann_ce = F.cross_entropy(model_dann.classifier(dann_source), ys[index_dann])
            dann_target = extract_features(model_dann, xt[target_index])
            alpha = reversal_factor(step, epoch + 1, num_batches, epochs)
            source_domain = discriminator(GradientReversal.apply(dann_source, alpha))
            target_domain = discriminator(GradientReversal.apply(dann_target, alpha))
            domain_loss = (
                F.cross_entropy(source_domain, torch.ones(len(order_dann), dtype=torch.long, device=device))
                + F.cross_entropy(target_domain, torch.zeros(len(order_dann), dtype=torch.long, device=device))
            )
            dann_loss_total = (hyperparameters["dann"]["source_ce_weight"] * dann_ce
                               + hyperparameters["dann"]["alignment_weight"] * domain_loss)
            opt_dann.zero_grad()
            opt_disc.zero_grad()
            dann_loss_total.backward()
            opt_dann.step()
            opt_disc.step()

            index_dsan = order_dsan.to(device)
            target_index = target_samplers[2].take(len(order_dsan)).to(device)
            dsan_source = extract_features(model_dsan, xs[index_dsan])
            dsan_ce = F.cross_entropy(model_dsan.classifier(dsan_source), ys[index_dsan])
            dsan_target = extract_features(model_dsan, xt[target_index])
            target_probabilities = F.softmax(model_dsan.classifier(dsan_target), dim=1)
            lmmd, _, _ = lmmd_loss(dsan_source, dsan_target, ys[index_dsan], target_probabilities)
            dsan_loss_total = (hyperparameters["dsan"]["source_ce_weight"] * dsan_ce
                               + hyperparameters["dsan"]["alignment_weight"] * lmmd)
            opt_dsan.zero_grad()
            dsan_loss_total.backward()
            opt_dsan.step()

            merge_models(models, weights)
            losses["loss_coral"] += float(coral_loss_total.detach())
            losses["loss_dann"] += float(dann_loss_total.detach())
            losses["loss_dsan"] += float(dsan_loss_total.detach())
            steps += 1

        history.append({
            "epoch": epoch + 1,
            **{name: value / steps for name, value in losses.items()},
            "steps": steps,
            "merges": steps,
            **epoch_eval.evaluate(models[0]),
        })
        print(f"Epoch {epoch + 1}/{epochs} completed with {steps} mini-batch soup merges.", flush=True)
    return history


def train_epoch_coral(model, optimizer, x_source, y_source, x_target, coral_weight, source_ce_weight, batch_size, source_generator, target_sampler, device):
    model.train()
    xs = torch.as_tensor(x_source, dtype=torch.float32, device=device)
    ys = torch.as_tensor(y_source, dtype=torch.long, device=device)
    xt = torch.as_tensor(x_target, dtype=torch.float32, device=device)
    
    total_sum, steps = 0.0, 0
    for order in torch.randperm(len(xs), generator=source_generator).split(batch_size):
        index = order.to(device)
        source_features = extract_features(model, xs[index])
        ce = torch.nn.functional.cross_entropy(model.classifier(source_features), ys[index])
        loss = source_ce_weight * ce
        
        target_index = target_sampler.take(len(order)).to(device)
        target_features = extract_features(model, xt[target_index])
        coral = coral_loss(source_features, target_features)
        loss = loss + coral_weight * coral
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_sum += loss.item()
        steps += 1
    return total_sum / steps


def train_epoch_dann(model, discriminator, opt_model, opt_disc, x_source, y_source, x_target, domain_weight, source_ce_weight, batch_size, source_generator, target_sampler, epoch, total_epochs, device):
    model.train()
    discriminator.train()
    xs = torch.as_tensor(x_source, dtype=torch.float32, device=device)
    ys = torch.as_tensor(y_source, dtype=torch.long, device=device)
    xt = torch.as_tensor(x_target, dtype=torch.float32, device=device)
    num_batches = max(len(xs), len(xt)) // batch_size
    
    total_sum, steps = 0.0, 0
    for step, order in enumerate(torch.randperm(len(xs), generator=source_generator).split(batch_size)):
        index = order.to(device)
        source_features = extract_features(model, xs[index])
        ce = torch.nn.functional.cross_entropy(model.classifier(source_features), ys[index])
        
        target_index = target_sampler.take(len(order)).to(device)
        target_features = extract_features(model, xt[target_index])
        
        loss = source_ce_weight * ce
        alpha = reversal_factor(step, epoch + 1, num_batches, total_epochs)
        source_domain = discriminator(GradientReversal.apply(source_features, alpha))
        target_domain = discriminator(GradientReversal.apply(target_features, alpha))
        domain_loss = (torch.nn.functional.cross_entropy(source_domain, torch.ones(len(order), dtype=torch.long, device=device))
                       + torch.nn.functional.cross_entropy(target_domain, torch.zeros(len(order), dtype=torch.long, device=device)))
        loss = loss + domain_weight * domain_loss
        
        opt_model.zero_grad()
        opt_disc.zero_grad()
        loss.backward()
        opt_model.step()
        opt_disc.step()
        
        total_sum += loss.item()
        steps += 1
    return total_sum / steps


def train_epoch_dsan(model, optimizer, x_source, y_source, x_target, lmmd_weight, source_ce_weight, batch_size, source_generator, target_sampler, device):
    model.train()
    xs = torch.as_tensor(x_source, dtype=torch.float32, device=device)
    ys = torch.as_tensor(y_source, dtype=torch.long, device=device)
    xt = torch.as_tensor(x_target, dtype=torch.float32, device=device)
    
    total_sum, steps = 0.0, 0
    for order in torch.randperm(len(xs), generator=source_generator).split(batch_size):
        index = order.to(device)
        source_features = extract_features(model, xs[index])
        ce = torch.nn.functional.cross_entropy(model.classifier(source_features), ys[index])
        
        target_index = target_sampler.take(len(order)).to(device)
        target_features = extract_features(model, xt[target_index])
        target_probabilities = torch.nn.functional.softmax(model.classifier(target_features), dim=1)
        
        loss = source_ce_weight * ce
        lmmd, _, _ = lmmd_loss(source_features, target_features, ys[index], target_probabilities)
        loss = loss + lmmd_weight * lmmd
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_sum += loss.item()
        steps += 1
    return total_sum / steps


def run_iterative_soup_one(
    transfer: Transfer,
    seed: int,
    weights: list[float],
    results_root: Path,
    device: torch.device,
    overwrite: bool,
    merge_frequency: str = "epoch",
    method_hyperparameters: dict[str, dict[str, float]] | None = None,
) -> None:
    if merge_frequency not in ("epoch", "minibatch"):
        raise ValueError(f"Unknown merging frequency: {merge_frequency}")
    weights = normalize_weights(weights)
    hyperparameters = DEFAULT_HYPERPARAMETERS if method_hyperparameters is None else method_hyperparameters
    expected_methods = ("deep_coral", "dann", "dsan")
    if set(hyperparameters) != set(expected_methods):
        raise ValueError(f"Hyperparameters must be provided for {expected_methods}")
    for method in expected_methods:
        if any(key not in hyperparameters[method] for key in ("learning_rate", "source_ce_weight", "alignment_weight")):
            raise ValueError(f"Missing hyperparameters for {method}")
        for key in ("learning_rate", "source_ce_weight", "alignment_weight"):
            value = hyperparameters[method][key]
            if not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"Hyperparameters for {method} must be finite and greater than zero")

    variant = "iterative_soup" if merge_frequency == "epoch" else "iterative_soup_minibatch"
    out = results_root / variant / f"seed_{seed}" / transfer.name
    checkpoint = source_only_checkpoint(transfer, seed)
    checkpoint_hash = sha256(checkpoint)
    if is_complete(out, SPLITS) and not overwrite:
        config = json.loads((out / "config.json").read_text(encoding="utf-8"))
        same_settings = (
            config.get("merging_frequency") == f"every {merge_frequency}"
            and config.get("ingredient_weights") == weights
            and config.get("method_hyperparameters") == hyperparameters
            and config.get("init_checkpoint_sha256") == checkpoint_hash
            and config.get("transfer") == transfer.name
            and config.get("seed") == seed
        )
        if same_settings:
            print(f"skip {variant} seed {seed} {transfer.name}: finished run in {out}", flush=True)
            return
        raise ValueError(f"{out} is complete but uses different soup settings; rerun with --overwrite")

    commit = clean_commit()
    print(f"=== Iterative Soup ({merge_frequency}, weights: {weights}), seed {seed}: {transfer.name}", flush=True)
    (out / "config.json").unlink(missing_ok=True)
    started = datetime.now(timezone.utc)

    label_map = load_label_map(transfer)

    source_x, source_y, source_meta = load_labeled(transfer.family, transfer.source)
    if source_meta["label_map"] != label_map:
        raise ValueError(f"Source label map does not match the checkpoint: {transfer.name}")
    target_x = load_unlabeled(transfer.family, transfer.target)

    model_coral = load_source_only_model(transfer, checkpoint).to(device)
    model_dann = load_source_only_model(transfer, checkpoint).to(device)
    model_dsan = load_source_only_model(transfer, checkpoint).to(device)

    epochs = BASELINE.get("epochs", 30)
    batch_size = BASELINE.get("batch_size", 32)
    weight_decay = BASELINE.get("weight_decay", 1e-4)

    opt_coral = torch.optim.Adam(model_coral.parameters(), lr=hyperparameters["deep_coral"]["learning_rate"],
                                 weight_decay=weight_decay)
    opt_dann = torch.optim.Adam(model_dann.parameters(), lr=hyperparameters["dann"]["learning_rate"],
                                weight_decay=weight_decay)
    opt_dsan = torch.optim.Adam(model_dsan.parameters(), lr=hyperparameters["dsan"]["learning_rate"],
                                weight_decay=weight_decay)

    discriminator = DomainDiscriminator(model_dann.classifier[0].in_features).to(device).train()
    opt_disc = torch.optim.Adam(discriminator.parameters(), lr=hyperparameters["dann"]["learning_rate"],
                                weight_decay=weight_decay, betas=DISCRIMINATOR_BETAS)

    history = []
    tic = time.perf_counter()

    if merge_frequency == "epoch":
        source_gen_coral = torch.Generator().manual_seed(seed)
        source_gen_dann = torch.Generator().manual_seed(seed)
        source_gen_dsan = torch.Generator().manual_seed(seed)
        target_sampler_coral = CyclicTargetSampler(len(target_x["train"]), seed)
        target_sampler_dann = CyclicTargetSampler(len(target_x["train"]), seed)
        target_sampler_dsan = CyclicTargetSampler(len(target_x["train"]), seed)
        for epoch in range(epochs):
            loss_coral = train_epoch_coral(
                model_coral, opt_coral, source_x["train"], source_y["train"], target_x["train"],
                hyperparameters["deep_coral"]["alignment_weight"],
                hyperparameters["deep_coral"]["source_ce_weight"],
                batch_size, source_gen_coral, target_sampler_coral, device
            )
            loss_dann = train_epoch_dann(
                model_dann, discriminator, opt_dann, opt_disc, source_x["train"], source_y["train"], target_x["train"],
                hyperparameters["dann"]["alignment_weight"], hyperparameters["dann"]["source_ce_weight"],
                batch_size, source_gen_dann, target_sampler_dann, epoch, epochs, device
            )
            loss_dsan = train_epoch_dsan(
                model_dsan, opt_dsan, source_x["train"], source_y["train"], target_x["train"],
                hyperparameters["dsan"]["alignment_weight"], hyperparameters["dsan"]["source_ce_weight"],
                batch_size, source_gen_dsan, target_sampler_dsan, device
            )
            merge_models([model_coral, model_dann, model_dsan], weights)
            history.append({
                "epoch": epoch + 1,
                "loss_coral": loss_coral,
                "loss_dann": loss_dann,
                "loss_dsan": loss_dsan,
                "steps": (len(source_x["train"]) + batch_size - 1) // batch_size,
                "merges": 1,
                **epoch_eval.evaluate(model_coral),
            })
            print(f"Epoch {epoch + 1}/{epochs} completed and merged via weighted soup.", flush=True)
    else:
        history = train_minibatch_soup(
            [model_coral, model_dann, model_dsan], discriminator, [opt_coral, opt_dann, opt_dsan], opt_disc,
            source_x["train"], source_y["train"], target_x["train"], hyperparameters, weights,
            epochs, batch_size, seed, device,
        )

    train_seconds = time.perf_counter() - tic
    final_model = model_coral

    (out / "predictions").mkdir(parents=True, exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in final_model.state_dict().items()}, out / "model_last.pt")
    write_train_log(out / "train_log.csv", history)

    for split in SPLITS:
        domain, part = split.split("_")
        x = source_x[part] if domain == "source" else target_x[part]
        np.savez_compressed(out / "predictions" / f"{split}.npz", y_pred=predict(final_model, x, device))

    write_json(out / "config.json", {
        "method": "iterative_weighted_soup",
        "transfer": transfer.name, "family": transfer.family,
        "source": transfer.source, "target": transfer.target, "label_map": label_map, "seed": seed,
        "init_checkpoint": str(checkpoint.relative_to(ROOT)), "init_checkpoint_sha256": checkpoint_hash,
        "ingredients": ["deep_coral", "dann", "dsan"],
        "ingredient_weights": weights,
        "merging_frequency": f"every {merge_frequency}",
        "method_hyperparameters": hyperparameters,
        "optimizer": "Adam (torch.optim.Adam, L2 weight decay)", **BASELINE,
        "model_selection": "last epoch", "adatime": ADATIME,
        **environment(device), "repository_commit": commit,
        "started_utc": started.isoformat(), "finished_utc": datetime.now(timezone.utc).isoformat(),
        "train_seconds": round(train_seconds, 1),
    })
    print(f"saved iterative soup {out} ({train_seconds:.0f}s training)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--transfer", nargs="+", choices=[t.name for t in TRANSFERS])
    which.add_argument("--all", action="store_true", help="all 12 transfers")
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=list(SEEDS))
    parser.add_argument("--weights", type=float, nargs=3, default=[1/3, 1/3, 1/3], 
                        help="Relative blending weights for [deep_coral, dann, dsan]. Default: uniform (1/3, 1/3, 1/3)")
    parser.add_argument("--merge-frequency", choices=("epoch", "minibatch"), default="epoch",
                        help="Merge the three models after each epoch or after every mini-batch")
    parser.add_argument("--hyperparameters-json", type=Path,
                        help="JSON with per-method learning_rate, source_ce_weight and alignment_weight")
    parser.add_argument("--output-dir", type=Path, help="default: results/")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--overwrite", action="store_true", help="retrain even if a finished run exists")
    args = parser.parse_args()

    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is not available")

    results_root = check_output_dir(args.output_dir or ROOT / "results")
    transfers = TRANSFERS if args.all else [get_transfer(name) for name in args.transfer]
    hyperparameters = None
    if args.hyperparameters_json:
        hyperparameters = json.loads(args.hyperparameters_json.read_text(encoding="utf-8"))

    for seed in args.seeds:
        for transfer in transfers:
            run_iterative_soup_one(
                transfer, seed, args.weights, results_root, torch.device(args.device), args.overwrite,
                args.merge_frequency, hyperparameters,
            )


if __name__ == "__main__":
    main()