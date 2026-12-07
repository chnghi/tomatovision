
import csv
from pathlib import Path
from collections import defaultdict

import numpy as np


methods = [
    "FULL",
    "M04",
    "WS_BGR",
    "HYBRID_AND",
    "HYBRID_OR"
]

metrics = [
    "iou",
    "dice",
    "boundary_f1",
    "area_error"
]

with open(
    "data/splits/laboro_objects.csv",
    encoding="utf-8-sig"
) as f:
    objects = [
        a for a in csv.DictReader(f)
        if a["split"] == "val"
    ]

with open(
    "reports/generated/hybrid_val.csv",
    encoding="utf-8-sig"
) as f:
    results = list(csv.DictReader(f))


def norm_path(value):
    return Path(value.strip()).resolve().as_posix().casefold()


# Index theo tung crop
by_crop = defaultdict(dict)

for row in results:
    crop = norm_path(row["object_image"])
    method = row["phuong_phap"]

    by_crop[crop][method] = row


samples = []

for obj in objects:
    crop = norm_path(obj["anh"])
    rows = by_crop.get(crop, {})

    if set(methods) - set(rows):
        raise ValueError("Thieu du lieu: " + crop)

    samples.append({
        "id_anh": obj["id_anh"],
        "nhan": obj["nhan"],
        "metrics": {
            method: {
                metric: float(rows[method][metric])
                for metric in metrics
            }
            for method in methods
        }
    })


def bootstrap_delta(rows, method_a, method_b, metric, n_boot=5000):
    clusters = defaultdict(list)

    for row in rows:
        delta = (
            row["metrics"][method_a][metric]
            - row["metrics"][method_b][metric]
        )
        clusters[row["id_anh"]].append(delta)

    ids = list(clusters)
    rng = np.random.default_rng(42)

    boot = np.zeros(n_boot)

    for i in range(n_boot):
        selected = rng.choice(
            ids, size=len(ids), replace=True
        )

        values = [
            value
            for image_id in selected
            for value in clusters[image_id]
        ]

        boot[i] = np.mean(values)

    return np.quantile(boot, [0.025, 0.975])


comparisons = [
    ("HYBRID_OR", "FULL"),
    ("HYBRID_OR", "WS_BGR"),
    ("HYBRID_OR", "M04"),
    ("HYBRID_OR", "HYBRID_AND")
]

groups = {
    "ALL": lambda a: True,
    "UNRIPE": lambda a: a["nhan"] == "unripe",
    "SEMI_RIPE": lambda a: a["nhan"] == "semi_ripe",
    "RIPE": lambda a: a["nhan"] == "ripe"
}

for group, condition in groups.items():
    subset = [a for a in samples if condition(a)]

    print(f"\n=== {group} ===")
    print(
        "Crop:", len(subset),
        "| Anh goc:", len(set(a["id_anh"] for a in subset))
    )

    for method_a, method_b in comparisons:
        print(f"\n{method_a} vs {method_b}")

        for metric in metrics:
            delta = np.mean([
                a["metrics"][method_a][metric]
                - a["metrics"][method_b][metric]
                for a in subset
            ])

            ci = bootstrap_delta(
                subset, method_a, method_b, metric
            )

            print(
                f"{metric:<13} "
                f"Delta={delta:+.4f} "
                f"CI95=[{ci[0]:+.4f}, {ci[1]:+.4f}]"
            )

print("\nHoan thanh so sanh truc tiep")
