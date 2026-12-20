
import csv
from collections import defaultdict

import numpy as np


methods = [
    "FULL",
    "M04",
    "WS_BGR_6_2",
    "WS_LAB_6_2",
    "WS_GL_6_2",
    "WS_GLAB_6_2",
    "WS_GL_8_2",
    "WS_GLAB_8_2"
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
    "reports/generated/watershed_variants_val.csv",
    encoding="utf-8-sig"
) as f:
    results = list(csv.DictReader(f))


if len(results) != len(objects) * len(methods):
    raise ValueError("So luong ket qua khong khop")


samples = []

for i, obj in enumerate(objects):
    chunk = results[i * len(methods):(i + 1) * len(methods)]

    if [a["phuong_phap"] for a in chunk] != methods:
        raise ValueError("Thu tu phuong phap khong khop")

    if any(
        a["id_anh"] != obj["id_anh"]
        or a["nhan"] != obj["nhan"]
        for a in chunk
    ):
        raise ValueError("Sai lien ket anh goc")

    samples.append({
        "id_anh": obj["id_anh"],
        "nhan": obj["nhan"],
        "metrics": {
            a["phuong_phap"]: {
                "iou": float(a["iou"]),
                "dice": float(a["dice"])
            }
            for a in chunk
        }
    })


def cluster_bootstrap(rows, method, metric, n_boot=2000):
    clusters = defaultdict(list)

    for row in rows:
        delta = (
            row["metrics"][method][metric]
            - row["metrics"]["FULL"][metric]
        )

        clusters[row["id_anh"]].append(delta)

    ids = list(clusters)

    rng = np.random.default_rng(42)
    boot = np.zeros(n_boot)

    for b in range(n_boot):
        selected = rng.choice(
            ids, size=len(ids), replace=True
        )

        values = [
            value
            for image_id in selected
            for value in clusters[image_id]
        ]

        boot[b] = np.mean(values)

    return np.quantile(boot, [0.025, 0.975])


groups = {
    "ALL": lambda a: True,
    "UNRIPE": lambda a: a["nhan"] == "unripe",
    "SEMI_RIPE": lambda a: a["nhan"] == "semi_ripe",
    "RIPE": lambda a: a["nhan"] == "ripe"
}

for group_name, condition in groups.items():
    subset = [a for a in samples if condition(a)]

    print(f"\n=== {group_name} ===")
    print("Crop:", len(subset))
    print("Anh goc:", len(set(a["id_anh"] for a in subset)))

    for method in methods:
        if method == "FULL":
            continue

        diou = np.array([
            a["metrics"][method]["iou"]
            - a["metrics"]["FULL"]["iou"]
            for a in subset
        ])

        ddice = np.array([
            a["metrics"][method]["dice"]
            - a["metrics"]["FULL"]["dice"]
            for a in subset
        ])

        ci = cluster_bootstrap(
            subset, method, "iou"
        )

        win = np.mean(diou > 0) * 100

        print(
            f"{method:<15} "
            f"dIoU={diou.mean()*100:+.2f}pp "
            f"CI95=[{ci[0]*100:+.2f}, {ci[1]*100:+.2f}] "
            f"dDice={ddice.mean()*100:+.2f}pp "
            f"Win={win:.2f}%"
        )

print("\nHoan thanh Cluster Bootstrap")
