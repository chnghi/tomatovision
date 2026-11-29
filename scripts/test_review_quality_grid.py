"""Kiểm thử dùng thư mục tạm; tuyệt đối không xác nhận nhãn dữ liệu thật."""
import csv
import json
import os
import tempfile
import unittest
from pathlib import Path

from scripts.review_quality_grid import ReviewData, condition, diverse_order, read_csv


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class GridTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.splits = self.root / 'data/splits'
        rows = []
        for label in ('fresh', 'rotten'):
            for i in range(60):
                rows.append(dict(duong_dan=f'{label}/IMG_202303{i % 28 + 1:02d}_{i}.jpg',
                    nhan=label, bai_toan='quality_grading', trang_thai='cho_kiem_tra',
                    sha256=f'{label}-{i}', nhom_nguon=''))
        write_csv(self.splits / 'manifest.csv', rows)
        self.original = {'duong_dan': rows[0]['duong_dan'], 'nhan': 'fresh', 'so_trai': '1'}
        write_csv(self.splits / 'quality_review.csv', [self.original])
        write_csv(self.splits / 'quality_auto_review.csv', [
            {'duong_dan': r['duong_dan'], 'nhan': r['nhan'], 'de_xuat': str(i % 3),
             'ung_vien_hinh_hoc': str((i + 1) % 3)} for i, r in enumerate(rows)])
        report = self.root / 'reports/quality_auto'
        report.mkdir(parents=True)
        (report / 'features.json').write_text(json.dumps({r['duong_dan']:
            {'border': i % 4 == 0, 'area': .04 if i % 4 == 1 else .2,
             'mask_iou': .7 if i % 4 == 2 else .95, 'solidity': .90 if i % 4 == 3 else .99}
            for i, r in enumerate(rows)}))

    def test_open_and_summary_never_save_manual_or_candidates(self):
        before = (self.splits / 'quality_review.csv').read_bytes()
        model = ReviewData(self.root)
        summary = model.summary()
        self.assertEqual(summary['mot_trai_da_xac_nhan'], {'fresh': 1, 'rotten': 0})
        self.assertEqual(summary['nhap_chua_xac_nhan'], 0)
        self.assertEqual((self.splits / 'quality_review.csv').read_bytes(), before)
        self.assertFalse(model.progress_path.exists())
        self.assertIsNone(model.export_if_ready())
        self.assertFalse(model.export_path.exists())

    def test_draft_resume_and_view_do_not_count_as_human(self):
        model = ReviewData(self.root)
        path = model.filtered_rows()[0]['duong_dan']
        before = model.manual_path.read_bytes()
        model.view.update(nhan='Rotten', de_xuat='0', trang=1)
        model.stage([path], '2')
        resumed = ReviewData(self.root)
        self.assertEqual(resumed.drafts, {path: '2'})
        self.assertEqual(resumed.view['trang'], 1)
        self.assertEqual(resumed.view['nhan'], 'Rotten')
        self.assertEqual(resumed.counts()['rotten'], 0)
        self.assertEqual(resumed.manual_path.read_bytes(), before)

    def test_confirmation_append_only_and_does_not_use_predictions(self):
        model = ReviewData(self.root)
        path = next(p for p, r in model.rows.items() if r['nhan'] == 'rotten' and r['de_xuat'] == '2')
        before = model.manual_path.read_bytes()
        model.stage([path], '1')
        count, exported = model.confirm()
        self.assertEqual(count, 1)
        self.assertIsNone(exported)
        self.assertTrue(model.manual_path.read_bytes().startswith(before))
        self.assertEqual(model.manual[path], {'duong_dan': path, 'nhan': 'rotten', 'so_trai': '1'})
        self.assertEqual(model.manual[self.original['duong_dan']], self.original)
        self.assertEqual(model.drafts, {})
        self.assertEqual(model.confirm()[0], 0)
        with self.assertRaises(ValueError):
            model.stage([self.original['duong_dan']], '2')

    def test_another_session_confirmed_same_path_no_duplicate_or_overwrite(self):
        a, b = ReviewData(self.root), ReviewData(self.root)
        path = a.filtered_rows()[0]['duong_dan']
        a.stage([path], '1')
        b.stage([path], '2')
        a.confirm()
        self.assertEqual(b.confirm()[0], 0)
        self.assertEqual(b.manual[path]['so_trai'], '1')
        self.assertEqual(len(read_csv(b.manual_path)), 2)

    def test_rotten_priority_diversity_complete_stable_and_filters(self):
        model = ReviewData(self.root)
        rows = model.filtered_rows()
        first = rows[:24]
        self.assertEqual({r['nhan'] for r in first}, {'rotten'})
        self.assertEqual(len({r['ngay_chup'] for r in first}), 24)
        self.assertGreater(len({r['dieu_kien'] for r in first}), 1)
        self.assertEqual({r['de_xuat'] for r in first}, {'0', '1', '2'})
        self.assertEqual(len(rows), 119)
        self.assertEqual(len({r['duong_dan'] for r in rows}), 119)
        self.assertEqual(rows, model.filtered_rows())
        model.view.update(nhan='Fresh', de_xuat='2')
        self.assertTrue(all(r['nhan'] == 'fresh' and r['de_xuat'] == '2' for r in model.filtered_rows()))
        model.view.update(nhan='Tất cả', de_xuat='Tất cả', tinh_trang='Đã duyệt')
        self.assertEqual([r['duong_dan'] for r in model.filtered_rows()], [self.original['duong_dan']])

    def test_export_only_after_both_classes_reach_300_and_only_human_single(self):
        rows = [dict(duong_dan=f'{label}/20230301_{i}.jpg', nhan=label,
                     bai_toan='quality_grading', trang_thai='cho_kiem_tra', sha256=f'{label}-{i}', nhom_nguon='')
                for label in ('fresh', 'rotten') for i in range(302)]
        write_csv(self.splits / 'manifest.csv', rows)
        (self.splits / 'quality_auto_review.csv').unlink()
        human = [{'duong_dan': r['duong_dan'], 'nhan': r['nhan'], 'so_trai': '1'}
                 for r in rows if int(Path(r['duong_dan']).stem.split('_')[-1]) < (300 if r['nhan'] == 'fresh' else 299)]
        human.append({'duong_dan': 'fresh/20230301_300.jpg', 'nhan': 'fresh', 'so_trai': '2'})
        write_csv(self.splits / 'quality_review.csv', human)
        model = ReviewData(self.root)
        self.assertIsNone(model.export_if_ready())
        model.stage(['rotten/20230301_299.jpg'], '1')
        count, exported = model.confirm()
        self.assertEqual(count, 1)
        self.assertEqual(exported, model.export_path)
        candidates = read_csv(exported)
        self.assertEqual(len(candidates), 600)
        self.assertEqual({r['xac_minh'] for r in candidates}, {'thu_cong'})
        self.assertEqual({r['split'] for r in candidates}, {''})
        self.assertEqual({r['so_trai'] for r in candidates}, {'1'})
        self.assertNotIn('fresh/20230301_300.jpg', {r['duong_dan'] for r in candidates})

    def test_mismatched_class_in_manual_or_proposal_is_rejected(self):
        write_csv(self.splits / 'quality_review.csv', [{**self.original, 'nhan': 'rotten'}])
        with self.assertRaises(ValueError):
            ReviewData(self.root)
        write_csv(self.splits / 'quality_review.csv', [self.original])
        write_csv(self.splits / 'quality_auto_review.csv', [
            {'duong_dan': self.original['duong_dan'], 'nhan': 'rotten', 'de_xuat': '1'}])
        with self.assertRaises(ValueError):
            ReviewData(self.root)

    def test_no_features_or_auto_still_reviews_all_images(self):
        (self.splits / 'quality_auto_review.csv').unlink()
        (self.root / 'reports/quality_auto/features.json').unlink()
        model = ReviewData(self.root)
        self.assertEqual(len(model.filtered_rows()), 119)
        self.assertEqual({r['dieu_kien'] for r in model.filtered_rows()}, {'chua_co_dac_trung'})
        self.assertEqual({r['de_xuat'] for r in model.filtered_rows()}, {''})
        self.assertEqual(condition({'error': 'bad image'}), 'chua_co_dac_trung')
        self.assertEqual(diverse_order([]), [])

    def full_review_fixture(self):
        rows = [dict(duong_dan=f'{label}/20230301_{i}.jpg', nhan=label,
                     bai_toan='quality_grading', trang_thai='cho_kiem_tra', sha256=f'{label}-{i}', nhom_nguon='')
                for label in ('fresh', 'rotten') for i in range(993)]
        write_csv(self.splits / 'manifest.csv', rows)
        (self.splits / 'quality_auto_review.csv').unlink()
        reviewed = [{'duong_dan': r['duong_dan'], 'nhan': r['nhan'],
                     'so_trai': '1' if i % 2 else '2'} for i, r in enumerate(rows)]
        write_csv(self.splits / 'quality_review.csv', reviewed[:200])
        source = self.root / 'reviewed_source.csv'
        write_csv(source, reviewed)
        for row in rows:
            image = self.root / 'data/raw' / row['duong_dan']
            image.parent.mkdir(parents=True, exist_ok=True)
            image.touch()
        return source, reviewed

    def test_import_full_review_backs_up_preserves_200_and_stops_without_export(self):
        source, reviewed = self.full_review_fixture()
        model = ReviewData(self.root)
        before = model.manual_path.read_bytes()
        result = model.import_reviewed(source)
        self.assertEqual(result['added_count'], 1786)
        self.assertEqual(result['after_count'], 1986)
        self.assertTrue(model.manual_path.read_bytes().startswith(before))
        self.assertEqual(Path(result['backup']).read_bytes(), before)
        self.assertEqual(read_csv(model.manual_path), reviewed)
        self.assertFalse(model.export_path.exists())
        self.assertFalse(model.progress_path.exists())
        second = model.import_reviewed(source)
        self.assertEqual(second['added_count'], 0)
        self.assertEqual(len(read_csv(model.manual_path)), 1986)

    def test_import_rejects_changed_existing_label_and_missing_image(self):
        source, reviewed = self.full_review_fixture()
        model = ReviewData(self.root)
        before = model.manual_path.read_bytes()
        changed = [dict(r) for r in reviewed]
        changed[0]['so_trai'] = '0'
        write_csv(source, changed)
        with self.assertRaises(ValueError):
            model.import_reviewed(source)
        self.assertEqual(model.manual_path.read_bytes(), before)
        write_csv(source, reviewed)
        (self.root / 'data/raw' / reviewed[-1]['duong_dan']).unlink()
        with self.assertRaises(ValueError):
            model.import_reviewed(source)
        self.assertEqual(model.manual_path.read_bytes(), before)

    def test_import_rejects_duplicate_wrong_class_and_incomplete_without_writes(self):
        model = ReviewData(self.root)
        before = model.manual_path.read_bytes()
        source = self.root / 'bad_import.csv'
        for rows in ([self.original, self.original], [{**self.original, 'nhan': 'rotten'}], [self.original]):
            write_csv(source, rows)
            with self.assertRaises(ValueError):
                model.import_reviewed(source)
            self.assertEqual(model.manual_path.read_bytes(), before)


@unittest.skipUnless(os.environ.get('TV_GRID_UI_TEST') == '1', 'Bật TV_GRID_UI_TEST=1 để chạy Tk')
class GridUITests(unittest.TestCase):
    def setUp(self):
        from PIL import Image
        import tkinter as tk
        GridTests.setUp(self)
        self.window = tk.Tk()
        self.window.withdraw()
        self.addCleanup(self.window.destroy)
        self.model = ReviewData(self.root)
        for path in self.model.rows:
            image_path = self.root / 'data/raw' / path
            image_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new('RGB', (80, 100), '#bb2211').save(image_path)
        from scripts.review_quality_grid import ReviewGrid
        self.ui = ReviewGrid(self.window, self.model)
        self.window.update_idletasks()

    def test_ui_batch_pages_zoom_filter_and_resume(self):
        self.assertEqual(len(self.ui.visible), 24)
        self.assertEqual({v.get() for v in self.ui.values.values()}, {'chua_chon'})
        before = self.model.manual_path.read_bytes()
        self.ui.select_page()
        self.assertEqual(len(self.ui.selected), 24)
        self.ui.assign_selected('2')
        self.assertEqual(len(self.model.drafts), 24)
        self.assertEqual({v.get() for v in self.ui.values.values()}, {'2'})
        self.assertEqual(self.model.manual_path.read_bytes(), before)
        first_path = self.ui.visible[0]['duong_dan']
        first_widget = self.ui.cards[first_path][0]
        self.ui.toggle(first_path)
        self.assertIs(self.ui.cards[first_path][0], first_widget)
        self.ui.zoom(first_path)
        tops = [w for w in self.window.winfo_children() if w.winfo_class() == 'Toplevel']
        self.assertEqual(len(tops), 1)
        tops[0].destroy()
        self.ui.move(1)
        self.assertEqual(self.model.view['trang'], 1)
        self.assertEqual(len(self.model.drafts), 24)
        restored = ReviewData(self.root)
        self.assertEqual(restored.view['trang'], 1)
        self.assertEqual(restored.drafts, self.model.drafts)
        self.ui.filters['nhan'].set('Fresh')
        self.ui.filters['de_xuat'].set('1')
        self.ui.change_filters()
        self.assertTrue(all(r['nhan'] == 'fresh' and r['de_xuat'] == '1' for r in self.ui.visible))

    def test_ui_confirmation_cancel_then_accept(self):
        from unittest.mock import patch
        before = self.model.manual_path.read_bytes()
        path = self.ui.visible[0]['duong_dan']
        self.ui.assign([path], '1')
        with patch('tkinter.messagebox.askyesno', return_value=False):
            self.ui.confirm()
        self.assertEqual(self.model.manual_path.read_bytes(), before)
        self.assertEqual(self.model.drafts, {path: '1'})
        with patch('tkinter.messagebox.askyesno', return_value=True):
            self.ui.confirm()
        self.assertEqual(len(self.model.manual), 2)
        self.assertEqual(self.model.manual[path]['so_trai'], '1')
        self.assertTrue(self.model.manual_path.read_bytes().startswith(before))
        self.assertEqual(self.model.drafts, {})


if __name__ == '__main__':
    unittest.main()
