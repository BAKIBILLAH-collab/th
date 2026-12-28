"""Evaluation-only metrics for inferred context and change detection."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def probe_chance_level(labels):
    labels = np.asarray(labels)
    if labels.ndim != 1 or labels.size == 0:
        raise ValueError("labels must be a non-empty one-dimensional array")
    n_layouts = int(np.unique(labels).size)
    return n_layouts, 1.0 / n_layouts


def linear_probe_accuracy(train_contexts, train_labels, test_contexts, test_labels,
                          epochs=200, seed=0):
    train_contexts = np.asarray(train_contexts, dtype=np.float32)
    test_contexts = np.asarray(test_contexts, dtype=np.float32)
    train_labels = np.asarray(train_labels)
    test_labels = np.asarray(test_labels)
    if train_contexts.ndim != 2 or test_contexts.ndim != 2:
        raise ValueError("context arrays must be two-dimensional")
    if len(train_contexts) != len(train_labels) or len(test_contexts) != len(test_labels):
        raise ValueError("context and label counts must match")
    if train_contexts.shape[1] != test_contexts.shape[1] or not len(train_contexts) or not len(test_contexts):
        raise ValueError("train and test contexts must be non-empty with matching dimensions")

    labels = np.unique(np.concatenate([train_labels, test_labels]))
    if not np.isin(test_labels, train_labels).all():
        raise ValueError("every probe-test layout must occur in the probe-training set")
    rng = np.random.RandomState(seed)

    def balance(contexts, targets):
        counts = [int(np.sum(targets == label)) for label in labels]
        if min(counts) == 0:
            raise ValueError("every layout needs probe samples in both splits")
        per_layout = min(counts)
        indices = np.concatenate([
            rng.choice(np.flatnonzero(targets == label), per_layout, replace=False)
            for label in labels
        ])
        return contexts[indices], targets[indices], per_layout

    train_contexts, train_labels, train_per_layout = balance(train_contexts, train_labels)
    test_contexts, test_labels, test_per_layout = balance(test_contexts, test_labels)
    class_by_label = {label: index for index, label in enumerate(labels)}
    train_y = np.asarray([class_by_label[label] for label in train_labels], dtype=np.int64)
    test_y = np.asarray([class_by_label[label] for label in test_labels], dtype=np.int64)
    mean = train_contexts.mean(0, keepdims=True)
    scale = train_contexts.std(0, keepdims=True)
    scale[scale < 1e-6] = 1.0
    train_x = torch.as_tensor((train_contexts - mean) / scale)
    test_x = torch.as_tensor((test_contexts - mean) / scale)
    train_y = torch.as_tensor(train_y, dtype=torch.long)
    test_y = torch.as_tensor(test_y, dtype=torch.long)

    torch.manual_seed(seed)
    probe = nn.Linear(train_x.shape[1], len(labels))
    optimizer = torch.optim.Adam(probe.parameters(), lr=0.03)
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = F.cross_entropy(probe(train_x), train_y)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        accuracy = float((probe(test_x).argmax(-1) == test_y).float().mean())
    return {
        "accuracy": accuracy,
        "n_layouts": len(labels),
        "chance_level": 1.0 / len(labels),
        "train_samples_per_layout": train_per_layout,
        "test_samples_per_layout": test_per_layout,
    }


def detection_metrics(fire_steps, switch_step, stable_steps):
    if stable_steps < 0:
        raise ValueError("stable_steps must be non-negative")
    fires = sorted(int(step) for step in fire_steps)
    stable_fires = sum(step < switch_step for step in fires) if switch_step is not None else len(fires)
    false_positive_rate = stable_fires / stable_steps if stable_steps else 0.0
    if switch_step is None:
        delay = None
    else:
        after_switch = [step for step in fires if step >= switch_step]
        delay = after_switch[0] - switch_step if after_switch else None
    return {
        "detection_delay": delay,
        "false_positives": stable_fires,
        "false_positive_rate": false_positive_rate,
    }
