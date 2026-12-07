import csv
from collections import defaultdict
from pathlib import Path
import numpy as np


methods = [
    "FULL",
    "M04",
    "WS_BGR_6_2",
    "WS_LAB_6_2",
    "DT_HSV_30"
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
    "reports/generated/shape_quality_val.csv",
    encoding="utf-8-sig"
) as f:
    results = list(csv.DictReader(f))



def norm_path(value):
    return Path(value.strip()).resolve().as_posix().casefold()


by_crop = defaultdict(dict)

for row in results:
    crop = norm_path(row["object_image"])
    method = row["phuong_phap"]

    if method in by_crop[crop]:
        raise ValueError(
            f"Trung ket qua: {crop} - {method}"
        )

    by_crop[crop][method] = row



samples = []

for obj in objects:
    crop = norm_path(obj["anh"])
    rows = by_crop.get(crop, {})

    if set(rows) != set(methods):
        raise ValueError(
            f"Thieu ket qua: {crop}"
        )

    samples.append({
        "id_anh": obj["id_anh"],
        "nhan": obj["nhan"],
        "metrics": {
            method: {
                "boundary_f1": float(
                    rows[method]["boundary_f1"]
                ),
                "area_error": float(
                    rows[method]["area_error"]
                )
            }
            for method in methods
        }
    })


if len(samples) != len(objects):
    raise ValueError("So mau khong khop")


print("So crop Validation:", len(samples))
print(
    "So anh goc:",
    len(set(a["id_anh"] for a in samples))
)


def bootstrap(rows, method, metric, n_boot=2000):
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

    for i in range(n_boot):
        selected = rng.choice(
            ids, size=len(ids), replace=True
        )

        values = [
            v for image_id in selected
            for v in clusters[image_id]
        ]

        boot[i] = np.mean(values)

    return np.quantile(boot, [0.025, 0.975])


groups = {
    "ALL": lambda a: True,
    "UNRIPE": lambda a: a["nhan"] == "unripe",
    "SEMI_RIPE": lambda a: a["nhan"] == "semi_ripe",
    "RIPE": lambda a: a["nhan"] == "ripe"
}

for group, condition in groups.items():
    subset = [a for a in samples if condition(a)]

    print(f"\n=== {group} ===")
    print("Crop:", len(subset))
    print("Anh goc:", len(set(a["id_anh"] for a in subset)))

    for method in methods:
        if method == "FULL":
            continue

        for metric in ["boundary_f1", "area_error"]:
            delta = np.mean([
                a["metrics"][method][metric]
                - a["metrics"]["FULL"][metric]
                for a in subset
            ])

            ci = bootstrap(
                subset, method, metric
            )

            print(
                f"{method:<15} {metric:<13} "
                f"Delta={delta:+.4f} "
                f"CI95=[{ci[0]:+.4f}, {ci[1]:+.4f}]"
            )

print("\nHoan thanh Shape Quality Bootstrap")
