"""TV-01: conservative OpenCV proposals; never write human labels or raw data.

Run: .venv/Scripts/python.exe scripts/auto_review_quality.py
Only the tuning dates select thresholds. Held-out dates are evaluated afterwards.
"""
import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
TEST_DATES = {'20230105', '20230106', '20230110'}
VERSION = 'opencv-v1'


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_image(path):
    # Decode with Pillow so EXIF rotations/mirrors are applied exactly once.
    with Image.open(path) as image:
        rgb = ImageOps.exif_transpose(image).convert('RGB')
        rgb.thumbnail((640, 640))
        return np.array(rgb)


def color_mask(rgb, strict=False):
    smooth = cv2.GaussianBlur(rgb, (5, 5), 0)
    hsv = cv2.cvtColor(smooth, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(smooth, cv2.COLOR_RGB2LAB)
    h, s, v = cv2.split(hsv)
    a, b = lab[:, :, 1], lab[:, :, 2]
    # Shadows on grey paper have low chroma; darkness alone is not foreground.
    colored = ((h < 43) | (h > 165)) & (s > (75 if strict else 48))
    chroma = (a > (143 if strict else 136)) | (b > (153 if strict else 143))
    mask = (colored & chroma & (v > 35)).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    # Fill internal highlights, calyx and dark blemishes without filling concavities.
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(mask, contours, -1, 255, cv2.FILLED)
    return mask


def mask_features(mask):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    areas = stats[1:, cv2.CC_STAT_AREA]
    minimum = max(mask.size * .0015, float(areas.max()) * .12) if len(areas) else 1
    ids = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= minimum]
    clean = np.isin(labels, ids).astype(np.uint8) * 255
    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {'components': 0, 'peaks': 0, 'area': 0., 'solidity': 0.,
                'circularity': 0., 'aspect': 0., 'border': False, 'centers': []}, clean
    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    hull_area = cv2.contourArea(cv2.convexHull(contour))
    perimeter = cv2.arcLength(contour, True)
    _, (w, h), _ = cv2.minAreaRect(contour)
    # Distance-transform peaks are candidate fruit interiors, not exact counts.
    # Suppress nearby peaks to avoid splitting a lobed single fruit many times.
    centers = []
    for i in ids:
        component = (labels == i).astype(np.uint8)
        distance = cv2.distanceTransform(component, cv2.DIST_L2, 5)
        distance = cv2.GaussianBlur(distance, (5, 5), 0)
        highest = float(distance.max())
        work = distance.copy()
        for _ in range(20):
            _, radius, _, (x, y) = cv2.minMaxLoc(work)
            if radius < max(5, .50 * highest):
                break
            # A smaller protrusion close to an existing center is not a new fruit.
            if all(np.hypot(x - cx, y - cy) > 1.3 * max(radius, cr)
                   for cx, cy, cr in centers):
                centers.append((x, y, round(radius, 2)))
            cv2.circle(work, (x, y), max(1, int(1.3 * radius)), 0, -1)
    border = bool(np.any(clean[0]) or np.any(clean[-1])
                  or np.any(clean[:, 0]) or np.any(clean[:, -1]))
    return {'components': len(ids), 'peaks': len(centers),
            'area': round(float(np.count_nonzero(clean) / mask.size), 5),
            'solidity': round(area / max(hull_area, 1), 4),
            'circularity': round(4 * np.pi * area / max(perimeter ** 2, 1), 4),
            'aspect': round(max(w, h) / max(min(w, h), 1), 4),
            'border': border, 'centers': centers}, clean


def extract(path):
    rgb = load_image(path)
    loose, mask = mask_features(color_mask(rgb))
    strict, strict_mask = mask_features(color_mask(rgb, strict=True))
    union = np.count_nonzero(mask | strict_mask)
    loose['mask_iou'] = round(np.count_nonzero(mask & strict_mask) / max(union, 1), 4)
    loose['strict_components'] = strict['components']
    loose['strict_peaks'] = strict['peaks']
    return loose


def predict(f, params):
    if f.get('error'):
        return '0', 'image_read_error'
    if f['components'] == 0 or not .015 < f['area'] < .78:
        return '0', 'foreground_missing_or_implausible'
    if f['border']:
        return '0', 'foreground_touches_edge'
    if f['mask_iou'] < params['iou']:
        return '0', 'color_thresholds_disagree'
    if f['components'] >= 2 and f['strict_components'] >= 2:
        return '2', 'multiple_separate_components'
    if (f['peaks'] >= 2 and f['strict_peaks'] >= 2
            and (f['solidity'] < .94 or f['aspect'] > 1.55)):
        return '2', 'multiple_distance_peaks_and_noncompact_shape'
    if (f['components'] == f['strict_components'] == 1
            and f['peaks'] == f['strict_peaks'] == 1
            and f['solidity'] >= params['solidity']
            and f['circularity'] >= params['circularity']
            and f['aspect'] <= params['aspect']):
        return '1', 'one_stable_compact_object'
    return '0', 'overlap_or_irregular_shape'


def metrics(rows):
    known = [r for r in rows if r['so_trai'] in ('1', '2')]
    order = ['1', '2', '0']
    matrix = [[sum(r['so_trai'] == truth and r['de_xuat'] == pred for r in rows)
               for pred in order] for truth in order]
    decided = [r for r in known if r['de_xuat'] != '0']
    safe_div = lambda a, b: a / b if b else None
    per_class = {}
    for label in ('1', '2'):
        tp = sum(r['so_trai'] == r['de_xuat'] == label for r in known)
        per_class[label] = {
            'precision': safe_div(tp, sum(r['de_xuat'] == label for r in known)),
            'recall': safe_div(tp, sum(r['so_trai'] == label for r in known)),
        }
    dangerous = sum(r['so_trai'] == '2' and r['de_xuat'] == '1' for r in known)
    return {'n': len(rows), 'known_count': len(known),
            'accuracy_all_known_abstentions_incorrect': safe_div(
                sum(r['so_trai'] == r['de_xuat'] for r in known), len(known)),
            'accuracy_decided_only': safe_div(
                sum(r['so_trai'] == r['de_xuat'] for r in decided), len(decided)),
            'unknown_rate': safe_div(sum(r['de_xuat'] == '0' for r in rows), len(rows)),
            'per_class': per_class, 'matrix_order': order, 'confusion_matrix': matrix,
            'multi_as_single': dangerous,
            'multi_as_single_rate': safe_div(dangerous, sum(r['so_trai'] == '2' for r in known))}


def session(row):
    match = re.search(r'202\d{5}', Path(row['duong_dan']).name)
    if not match:
        raise ValueError('No capture date for manual row: ' + row['duong_dan'])
    return match.group()


def evaluated(rows, features, params):
    result = []
    for row in rows:
        pred, reason = predict(features[row['duong_dan']], params)
        result.append({**row, 'de_xuat': pred, 'ly_do': reason})
    return result


def contact_sheet(rows, path, features, title):
    chosen = rows[:18]
    sheet = Image.new('RGB', (1200, 55 + 285 * max(1, (len(chosen) + 5) // 6)), 'white')
    draw = ImageDraw.Draw(sheet)
    draw.text((10, 10), title, fill='black')
    if not chosen:
        draw.text((10, 35), 'No cases in this evaluation.', fill='black')
    for i, row in enumerate(chosen):
        name = row['duong_dan']
        try:
            rgb = load_image(ROOT / 'data/raw' / name)
            mask = color_mask(rgb)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(rgb, contours, -1, (0, 210, 255), 2)
            for x, y, radius in features[name].get('centers', []):
                cv2.circle(rgb, (x, y), int(radius), (0, 255, 0), 2)
            tile = Image.fromarray(rgb)
            tile.thumbnail((195, 215))
        except (OSError, ValueError):
            tile = Image.new('RGB', (195, 215), 'grey')
        x, y = i % 6 * 200, 55 + i // 6 * 285
        sheet.paste(tile, (x, y))
        text = (f'{i}: {row["nhan"]} human={row.get("so_trai", "?")} auto={row["de_xuat"]}\n'
                f'{Path(name).name[:27]}\n{row["ly_do"][:28]}')
        draw.text((x + 2, y + 218), text, fill='black')
    sheet.save(path)
    write_csv(path.with_suffix('.csv'), chosen, list(rows[0]) if rows else ['duong_dan'])


def overlap_stress(params, report):
    """Separate synthetic diagnostic; never add these cases to dataset metrics."""
    sheet = Image.new('RGB', (960, 380), 'white')
    results = []
    for i, separation in enumerate((40, 60, 85)):
        rgb = np.full((320, 320, 3), 225, np.uint8)
        cv2.circle(rgb, (120, 160), 65, (210, 40, 20), -1)
        cv2.circle(rgb, (120 + separation, 160), 65, (210, 40, 20), -1)
        f, mask = mask_features(color_mask(rgb))
        strict, strict_mask = mask_features(color_mask(rgb, strict=True))
        f.update(strict_components=strict['components'], strict_peaks=strict['peaks'],
                 mask_iou=float(np.count_nonzero(mask & strict_mask) /
                                max(1, np.count_nonzero(mask | strict_mask))))
        pred, reason = predict(f, params)
        results.append({'separation_px': separation, 'synthetic_truth': '2',
                        'de_xuat': pred, 'ly_do': reason})
        sheet.paste(Image.fromarray(rgb), (320 * i, 25))
        ImageDraw.Draw(sheet).text((320 * i + 5, 345),
            f'SYNTHETIC: truth=2 auto={pred}\ncenter separation={separation}px', fill='black')
    ImageDraw.Draw(sheet).text((5, 5), 'Synthetic overlap stress test - separate from real-image metrics', fill='black')
    sheet.save(report / 'synthetic_overlap_failures.jpg')
    write_csv(report / 'synthetic_overlap_stress.csv', results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-dir', type=Path, default=ROOT / 'reports/quality_auto')
    parser.add_argument('--output', type=Path, default=ROOT / 'data/splits/quality_auto_review.csv')
    args = parser.parse_args()
    report = args.report_dir.resolve()
    output = args.output.resolve()
    # Restrict destinations: an accidental CLI argument must not overwrite raw/manual/manifest.
    protected = {ROOT / 'data/splits/manifest.csv', ROOT / 'data/splits/quality_review.csv'}
    if not output.is_relative_to(ROOT / 'data/splits') or output in protected:
        parser.error('--output must be a separate proposal CSV inside data/splits')
    if not report.is_relative_to(ROOT / 'reports'):
        parser.error('--report-dir must be inside reports')
    report.mkdir(parents=True, exist_ok=True)
    manifest_path = ROOT / 'data/splits/manifest.csv'
    manual_path = ROOT / 'data/splits/quality_review.csv'
    before = {str(p.relative_to(ROOT)): digest(p) for p in (manifest_path, manual_path)}
    eligible = [r for r in read_csv(manifest_path) if r['bai_toan'] == 'quality_grading'
                and r['trang_thai'] == 'cho_kiem_tra']
    manual = read_csv(manual_path)
    lookup = {r['duong_dan']: r for r in eligible}
    if len(lookup) != len(eligible) or len({r['duong_dan'] for r in manual}) != len(manual):
        raise ValueError('Duplicate manifest/manual paths')
    for row in manual:
        if row['duong_dan'] not in lookup or row['nhan'] != lookup[row['duong_dan']]['nhan']:
            raise ValueError('Manual/manifest mismatch')
        if row['so_trai'] not in ('0', '1', '2'):
            raise ValueError('Invalid manual count')
    manual_paths = {r['duong_dan'] for r in manual}
    remaining = [r for r in eligible if r['duong_dan'] not in manual_paths]
    tune = [r for r in manual if session(r) not in TEST_DATES]
    test = [r for r in manual if session(r) in TEST_DATES]
    tune_hashes = {lookup[r['duong_dan']]['sha256'] for r in tune}
    test_hashes = {lookup[r['duong_dan']]['sha256'] for r in test}
    if tune_hashes & test_hashes:
        raise ValueError('Identical image crosses tuning/test split')
    features = {}
    # Extract tuning features first. Test results cannot affect parameter selection.
    for row in tune:
        features[row['duong_dan']] = extract(ROOT / 'data/raw' / row['duong_dan'])
    candidates = []
    for solidity, circularity, aspect, iou in [
        (.94, .75, 1.40, .85), (.92, .70, 1.50, .80),
        (.90, .65, 1.60, .75), (.96, .80, 1.35, .90),
    ]:
        params = dict(solidity=solidity, circularity=circularity, aspect=aspect, iou=iou)
        score = metrics(evaluated(tune, features, params))
        candidates.append({'parameters': params, 'metrics': score})
    # First minimize dangerous multi->single errors; then all-known accuracy.
    best = min(candidates, key=lambda r: (r['metrics']['multi_as_single'],
               -r['metrics']['accuracy_all_known_abstentions_incorrect']))
    params = best['parameters']
    print('Locked parameters from tuning only:', params, flush=True)
    write_csv(report / 'evaluation_split.csv', [
        {'duong_dan': r['duong_dan'], 'nhan': r['nhan'], 'so_trai': r['so_trai'],
         'capture_date_proxy': session(r), 'subset': subset}
        for subset, rows in [('tune', tune), ('test', test)] for r in rows])
    for i, row in enumerate(test + remaining):
        path = row['duong_dan']
        try:
            features[path] = extract(ROOT / 'data/raw' / path)
        except (OSError, ValueError, cv2.error) as exc:
            features[path] = {'error': str(exc)}
        if (i + 1) % 100 == 0:
            print(f'Processed {i + 1}/{len(test) + len(remaining)}', flush=True)
    tune_eval = evaluated(tune, features, params)
    test_eval = evaluated(test, features, params)
    write_csv(report / 'manual_predictions.csv', [
        {**r, 'subset': subset} for subset, rows in [('tune', tune_eval), ('test', test_eval)] for r in rows])
    supported_labels = {r['nhan'] for r in tune if r['so_trai'] in ('1', '2')} & {
        r['nhan'] for r in test if r['so_trai'] in ('1', '2')}
    proposals = []
    for row in remaining:
        path = row['duong_dan']
        pred, reason = predict(features[path], params)
        # No Rotten human examples: retain the geometric candidate but abstain publicly.
        supported = row['nhan'] in supported_labels
        proposals.append({'duong_dan': path, 'nhan': row['nhan'],
            'de_xuat': pred if supported else '0', 'ung_vien_hinh_hoc': pred,
            'ly_do': reason if supported else 'no_manual_validation_for_' + row['nhan'] + ';' + reason,
            'trang_thai': 'de_xuat_chua_xac_minh', 'phuong_phap': VERSION,
            'pham_vi_danh_gia': 'fresh_early_capture_dates_only',
            'can_duyet_lai': '1',
            'uu_tien_duyet': 'cao' if pred in ('0', '1') or not supported else 'thuong'})
    proposal_fields = ['duong_dan', 'nhan', 'de_xuat', 'ung_vien_hinh_hoc', 'ly_do',
                       'trang_thai', 'phuong_phap', 'pham_vi_danh_gia', 'can_duyet_lai', 'uu_tien_duyet']
    write_csv(output, proposals, proposal_fields)
    write_csv(report / 'review_queue.csv', [r for r in proposals if r['de_xuat'] == '0'], proposal_fields)
    (report / 'features.json').write_text(json.dumps(features, indent=2), encoding='utf-8')
    after = {str(p.relative_to(ROOT)): digest(p) for p in (manifest_path, manual_path)}
    if before != after:
        raise RuntimeError('Protected CSV changed during run')
    summary = {'version': VERSION, 'parameters': params, 'tuning_candidates': candidates,
        'split_rule': 'capture date proxy; test dates ' + ','.join(sorted(TEST_DATES)),
        'tuning': metrics(tune_eval), 'test': metrics(test_eval),
        'eligible_distribution': dict(Counter(r['nhan'] for r in eligible)),
        'manual_distribution': dict(Counter(r['nhan'] + '/' + r['so_trai'] for r in manual)),
        'tune_distribution': dict(Counter(r['nhan'] + '/' + r['so_trai'] for r in tune)),
        'test_distribution': dict(Counter(r['nhan'] + '/' + r['so_trai'] for r in test)),
        'remaining_count': len(remaining),
        'proposal_distribution': dict(Counter(r['nhan'] + '/' + r['de_xuat'] for r in proposals)),
        'proposal_unknown_rate': (sum(r['de_xuat'] == '0' for r in proposals) / len(proposals)
                                  if proposals else None),
        'read_errors': sum('error' in f for f in features.values()),
        'synthetic_overlap_stress_separate_from_real_metrics': overlap_stress(params, report),
        'protected_csv_sha256_before': before, 'protected_csv_sha256_after': after,
        'limitations': ['No overall accuracy claim: all 200 manual labels are Fresh from early capture dates.',
            'Date is a proxy, not a verified fruit identity; near-duplicate/fruit leakage remains possible.',
            'Initial contact sheets included manual images before date split; evaluation is exploratory.',
            'Rotten proposals are 0 until human validation; geometric candidates are unvalidated.',
            'Severe occlusion, small secondary fruit, low chroma, stems and irregular fruit can fail.',
            'Synthetic overlapping circles: two severe overlaps are incorrectly proposed as 1; this is not a production-safe filter.',
            'Distance peaks do not guarantee an exact fruit count; no instance masks are available.',
            'All automatic outputs, including 1 and 2, require human confirmation.']}
    (report / 'metrics.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    for name, rows, title in [
        ('correct_test', [r for r in test_eval if r['de_xuat'] == r['so_trai'] and r['de_xuat'] != '0'], 'Held-out correct decisions'),
        ('wrong_test', [r for r in test_eval if r['de_xuat'] != r['so_trai'] and r['de_xuat'] != '0'], 'Held-out incorrect decisions (abstentions excluded)'),
        ('uncertain_test', [r for r in test_eval if r['de_xuat'] == '0'], 'Held-out abstentions (0)'),
        ('uncertain_remaining', [r for r in proposals if r['de_xuat'] == '0'], 'Unreviewed proposals: unknown (no human truth)'),
    ]:
        # Sort true multi-fruit first for correct/unknown sheets to expose overlap behavior.
        rows = sorted(rows, key=lambda r: (r.get('so_trai') != '2', r['duong_dan']))
        contact_sheet(rows, report / (name + '.jpg'), features, title)
    rng = random.Random(2026)
    for label in ('1', '2'):
        selected = [r for r in proposals if r['de_xuat'] == label]
        contact_sheet(rng.sample(selected, min(18, len(selected))),
                      report / ('proposed_' + label + '.jpg'), features,
                      'Unverified proposals - no human truth')
    print(json.dumps({k: summary[k] for k in ('tuning', 'test', 'proposal_distribution', 'proposal_unknown_rate')}, indent=2))


if __name__ == '__main__':
    main()
