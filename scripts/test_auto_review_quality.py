"""Small regression checks for EXIF, abstentions and human-label protection."""
import csv
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from scripts.auto_review_quality import color_mask, load_image, mask_features, metrics, predict
from scripts.review_quality import pending_rows


class QualityReviewTests(unittest.TestCase):
    params = dict(solidity=.90, circularity=.65, aspect=1.60, iou=.75)

    def features(self, rgb):
        f, mask = mask_features(color_mask(rgb))
        strict, strict_mask = mask_features(color_mask(rgb, strict=True))
        f.update(strict_components=strict['components'], strict_peaks=strict['peaks'],
                 mask_iou=np.count_nonzero(mask & strict_mask) / max(1, np.count_nonzero(mask | strict_mask)))
        return f

    def test_shadow_noise_and_touching_fruits(self):
        rgb = np.full((320, 320, 3), 225, np.uint8)
        cv2.circle(rgb, (95, 130), 65, (75, 75, 75), -1)  # dark neutral shadow
        cv2.circle(rgb, (160, 160), 65, (210, 40, 20), -1)
        cv2.circle(rgb, (20, 20), 2, (210, 40, 20), -1)  # tiny red noise
        self.assertEqual(predict(self.features(rgb), self.params)[0], '1')
        cv2.circle(rgb, (245, 160), 57, (210, 40, 20), -1)
        f = self.features(rgb)
        self.assertEqual(f['components'], 1)
        self.assertEqual(predict(f, self.params)[0], '2')

    def test_empty_and_cropped_images_abstain(self):
        rgb = np.full((320, 320, 3), 225, np.uint8)
        self.assertEqual(predict(self.features(rgb), self.params)[0], '0')
        cv2.circle(rgb, (5, 160), 65, (210, 40, 20), -1)
        self.assertEqual(predict(self.features(rgb), self.params)[0], '0')

    def test_exif_rotation_and_mirroring(self):
        with tempfile.TemporaryDirectory() as tmp:
            rgb = np.zeros((40, 60, 3), np.uint8)
            rgb[:20, :20] = (255, 0, 0)
            for orientation, expected_shape, red_position in [
                (6, (60, 40, 3), (5, 35)), (2, (40, 60, 3), (5, 55)),
            ]:
                image = Image.fromarray(rgb)
                exif = image.getexif()
                exif[274] = orientation
                path = Path(tmp) / f'{orientation}.jpg'
                image.save(path, exif=exif, quality=100, subsampling=0)
                result = load_image(path)
                self.assertEqual(result.shape, expected_shape)
                self.assertGreater(int(result[red_position][0]), 240)
                self.assertLess(int(result[red_position][1]), 10)

    def test_metrics_count_abstentions_and_dangerous_errors(self):
        result = metrics([{'so_trai': a, 'de_xuat': b}
                          for a, b in [('1', '1'), ('2', '1'), ('2', '0'), ('2', '2')]])
        self.assertEqual(result['confusion_matrix'], [[1, 0, 0], [1, 1, 1], [0, 0, 0]])
        self.assertEqual(result['accuracy_all_known_abstentions_incorrect'], .5)
        self.assertEqual(result['per_class']['2']['recall'], 1 / 3)
        self.assertEqual(result['multi_as_single_rate'], 1 / 3)
        self.assertIsNone(metrics([])['accuracy_decided_only'])

    def test_queue_never_replaces_human_rows_or_class_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            splits = root / 'data/splits'
            splits.mkdir(parents=True)
            def write(name, rows):
                with (splits / name).open('w', newline='', encoding='utf-8') as f:
                    writer = csv.DictWriter(f, fieldnames=rows[0])
                    writer.writeheader()
                    writer.writerows(rows)
            write('manifest.csv', [dict(duong_dan=p, nhan='fresh', bai_toan='quality_grading',
                  trang_thai='cho_kiem_tra') for p in ('a.jpg', 'b.jpg', 'c.jpg')])
            write('quality_review.csv', [dict(duong_dan='a.jpg', nhan='fresh', so_trai='2')])
            write('queue.csv', [dict(duong_dan=p, nhan='fresh', de_xuat=n)
                               for p, n in [('a.jpg', '0'), ('b.jpg', '0'), ('c.jpg', '1')]])
            manual = splits / 'quality_review.csv'
            before = manual.read_bytes()
            rows, _ = pending_rows(root, splits / 'queue.csv')
            self.assertEqual([r['duong_dan'] for r in rows], ['b.jpg'])
            self.assertNotIn('so_trai', rows[0])
            self.assertEqual(manual.read_bytes(), before)
            rows, _ = pending_rows(root, splits / 'queue.csv', include_decided=True)
            self.assertEqual([r['duong_dan'] for r in rows], ['b.jpg', 'c.jpg'])
            write('bad_queue.csv', [dict(duong_dan='b.jpg', nhan='rotten', de_xuat='0')])
            with self.assertRaises(ValueError):
                pending_rows(root, splits / 'bad_queue.csv')


if __name__ == '__main__':
    unittest.main()
