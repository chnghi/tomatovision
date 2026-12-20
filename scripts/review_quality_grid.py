"""Duyệt 24 ảnh/trang: nháp tự lưu, chỉ xác nhận thủ công mới thêm vào CSV.

Chạy từ thư mục dự án: .venv/Scripts/python.exe scripts/review_quality_grid.py
--summary chỉ xem thống kê, không mở cửa sổ hoặc ghi dữ liệu.
"""
import argparse
import csv
import hashlib
import json
import os
import random
import re
from collections import Counter, defaultdict, deque
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
PAGE_SIZE = 24
COUNTS = {'1': 'Một trái', '2': 'Nhiều trái', '0': 'Không rõ'}
FIELDS = ['duong_dan', 'nhan', 'so_trai']


def read_csv(path):
    if not path.exists():
        return []
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def capture_date(path):
    match = re.search(r'202\d{5}', Path(path).name)
    return match.group() if match else 'khong_ro_ngay'


def condition(features):
    """Nhóm điều kiện gần đúng từ đặc trưng đã có, không đánh giá ảnh dễ/khó."""
    if not features or 'error' in features:
        return 'chua_co_dac_trung'
    if features.get('border'):
        return 'sat_mep'
    if features.get('mask_iou', 1) < .85:
        return 'mau_kho_tach'
    if features.get('area', 1) < .07:
        return 'vat_the_nho'
    if features.get('solidity', 1) < .94:
        return 'hinh_dang_phuc_tap'
    return 'hinh_dang_gon'


def diverse_order(rows):
    """Luân phiên ngày, rồi nhóm điều kiện/đề xuất; không chỉ lấy auto=1."""
    days = defaultdict(lambda: defaultdict(list))
    for row in sorted(rows, key=lambda r: r['duong_dan']):
        key = (row['dieu_kien'], row['de_xuat'], row['ung_vien_hinh_hoc'])
        days[row['ngay_chup']][key].append(row)
    rng = random.Random(42)
    dates = sorted(days)
    rng.shuffle(dates)
    queues = []
    for date in dates:
        groups = list(days[date].values())
        rng.shuffle(groups)
        for group in groups:
            rng.shuffle(group)
        queues.append(deque(deque(group) for group in groups))
    result = []
    while any(queues):
        for queue in queues:
            if queue:
                group = queue.popleft()
                result.append(group.popleft())
                if group:
                    queue.append(group)
    return result


@contextmanager
def save_lock(path):
    """Chặn hai cửa sổ grid cùng ghi nhãn; khóa tự nhả khi tiến trình dừng."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as f:
        if f.tell() == 0:
            f.write(b'0')
            f.flush()
        f.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            f.seek(0)
            if os.name == 'nt':
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f, fcntl.LOCK_UN)


class ReviewData:
    def __init__(self, root=ROOT, target=300):
        self.root = Path(root)
        self.splits = self.root / 'data/splits'
        self.manual_path = self.splits / 'quality_review.csv'
        self.progress_path = self.splits / 'quality_grid_progress.json'
        self.export_path = self.splits / 'quality_clean_candidates.csv'
        self.target = target
        eligible = [r for r in read_csv(self.splits / 'manifest.csv')
                    if r['bai_toan'] == 'quality_grading' and r['trang_thai'] == 'cho_kiem_tra']
        self.manifest = {r['duong_dan']: r for r in eligible}
        if len(eligible) != len(self.manifest):
            raise ValueError('Manifest có đường dẫn trùng.')
        features_path = self.root / 'reports/quality_auto/features.json'
        features = json.loads(features_path.read_text(encoding='utf-8')) if features_path.exists() else {}
        auto = {}
        for r in read_csv(self.splits / 'quality_auto_review.csv'):
            path = r['duong_dan']
            if path not in self.manifest or r['nhan'] != self.manifest[path]['nhan']:
                raise ValueError('Đề xuất không khớp manifest: ' + path)
            if path in auto or r['de_xuat'] not in COUNTS:
                raise ValueError('Đề xuất bị trùng hoặc không hợp lệ: ' + path)
            auto[path] = r
        self.rows = {}
        for path, r in self.manifest.items():
            proposal = auto.get(path, {})
            self.rows[path] = {**r, 'de_xuat': proposal.get('de_xuat', ''),
                'ung_vien_hinh_hoc': proposal.get('ung_vien_hinh_hoc', ''),
                'ngay_chup': capture_date(path), 'dieu_kien': condition(features.get(path))}
        self.refresh_manual()
        state = json.loads(self.progress_path.read_text(encoding='utf-8')) if self.progress_path.exists() else {}
        self.drafts = {p: n for p, n in state.get('nhap_chua_xac_nhan', {}).items()
                       if p in self.rows and p not in self.manual and n in COUNTS}
        self.view = {'nhan': 'Tất cả', 'de_xuat': 'Tất cả', 'tinh_trang': 'Chưa duyệt',
                     'trang': 0, **state.get('man_hinh', {})}

    def refresh_manual(self):
        self.manual = {}
        for r in read_csv(self.manual_path):
            path = r['duong_dan']
            if (path not in self.manifest or r['nhan'] != self.manifest[path]['nhan']
                    or r['so_trai'] not in COUNTS or path in self.manual):
                raise ValueError('Nhãn thủ công trùng/không khớp manifest: ' + path)
            self.manual[path] = r

    def counts(self):
        counts = Counter(r['nhan'] for r in self.manual.values() if r['so_trai'] == '1')
        return {label: counts[label] for label in ('fresh', 'rotten')}

    def import_reviewed(self, source):
        """Nhập CSV mà người dùng đã xác nhận là kết quả duyệt thủ công của họ.

        Không lấy nhãn tự động, không xuất ứng viên hoặc chia tập trong bước này.
        """
        source = Path(source).resolve()
        source_bytes = source.read_bytes()
        rows = read_csv(source)
        lookup = {}
        for r in rows:
            path = r['duong_dan']
            if (path in lookup or path not in self.manifest or r['so_trai'] not in COUNTS
                    or r['nhan'] != self.manifest[path]['nhan'] or set(r) != set(FIELDS)):
                raise ValueError('Bản nhập trùng/không hợp lệ/khác nhãn: ' + path)
            image = (self.root / 'data/raw' / path).resolve()
            if not image.is_relative_to((self.root / 'data/raw').resolve()) or not image.is_file():
                raise ValueError('Đường dẫn ảnh không hợp lệ hoặc không tồn tại: ' + path)
            lookup[path] = r
        if len(self.manifest) != 1986 or set(lookup) != set(self.manifest):
            raise ValueError('Bản nhập và manifest phải khớp đủ 1.986 đường dẫn duy nhất.')
        with save_lock(self.splits / 'quality_grid_save.lock'):
            self.refresh_manual()
            original = list(self.manual.values())
            if any(lookup.get(r['duong_dan']) != r for r in original):
                raise ValueError('Bản nhập làm thay đổi kết quả thủ công đã có.')
            before = self.manual_path.read_bytes()
            before_hash = hashlib.sha256(before).hexdigest()
            report_dir = self.root / 'reports/quality_grid'
            report_dir.mkdir(parents=True, exist_ok=True)
            backup = report_dir / f'quality_review_before_merge_{before_hash[:12]}.csv'
            if backup.exists() and backup.read_bytes() != before:
                raise ValueError('Bản sao lưu đã tồn tại nhưng khác nội dung.')
            backup.write_bytes(before)
            additions = [{k: r[k] for k in FIELDS} for r in rows if r['duong_dan'] not in self.manual]
            # Giữ nguyên mọi byte cũ; thêm tất cả dòng mới bằng một lần ghi thay thế nguyên tử.
            import io
            buffer = io.StringIO(newline='')
            csv.DictWriter(buffer, fieldnames=FIELDS).writerows(additions)
            payload = before + (b'\n' if before and not before.endswith((b'\n', b'\r')) else b'')
            payload += buffer.getvalue().encode('utf-8')
            tmp = self.manual_path.with_suffix('.merge.tmp')
            tmp.write_bytes(payload)
            # Phát hiện cửa sổ/công cụ cũ ghi vào tệp trong khi đang hợp nhất.
            if self.manual_path.read_bytes() != before or source.read_bytes() != source_bytes:
                raise ValueError('Tệp chính hoặc bản nhập vừa thay đổi; dừng hợp nhất để kiểm tra lại.')
            tmp.replace(self.manual_path)
            self.refresh_manual()
            preserved = all(self.manual.get(r['duong_dan']) == r for r in original)
            if not self.manual_path.read_bytes().startswith(before) or not preserved:
                raise RuntimeError('Kiểm tra bảo toàn kết quả ban đầu thất bại.')
            summary = {'source': str(source), 'backup': str(backup),
                'source_sha256': hashlib.sha256(source_bytes).hexdigest(),
                'before_sha256': before_hash, 'after_sha256': hashlib.sha256(payload).hexdigest(),
                'before_count': len(original), 'added_count': len(additions), 'after_count': len(self.manual),
                'unique_paths': len(self.manual), 'paths_exist_and_labels_match_manifest': True,
                'initial_records_preserved': preserved, 'original_bytes_preserved_as_prefix': True,
                'distribution': {label: {n: sum(r['nhan'] == label and r['so_trai'] == n
                    for r in self.manual.values()) for n in COUNTS} for label in ('fresh', 'rotten')},
                'confirmed_single_fruit': self.counts(),
                'provenance': 'User explicitly confirmed all labels in the source were reviewed manually.',
                'train_val_test_created': False}
            (report_dir / 'merge_verification.json').write_text(
                json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
        return summary

    def stage(self, paths, count):
        if count not in COUNTS:
            raise ValueError('Số trái chỉ được là 1, 2 hoặc 0.')
        for path in paths:
            if path not in self.rows or path in self.manual:
                raise ValueError('Không sửa kết quả đã xác nhận: ' + path)
        self.drafts.update(dict.fromkeys(paths, count))
        self.save_progress()

    def save_progress(self):
        self.splits.mkdir(parents=True, exist_ok=True)
        tmp = self.progress_path.with_suffix('.tmp')
        tmp.write_text(json.dumps({'phien_ban': 1, 'nhap_chua_xac_nhan': self.drafts,
                                  'man_hinh': self.view}, ensure_ascii=False, indent=2), encoding='utf-8')
        tmp.replace(self.progress_path)

    def filtered_rows(self):
        rows = []
        for path, r in self.rows.items():
            if self.view['nhan'] != 'Tất cả' and r['nhan'] != self.view['nhan'].lower():
                continue
            proposal = self.view['de_xuat']
            if proposal != 'Tất cả' and r['de_xuat'] != ('' if proposal == 'Chưa có' else proposal):
                continue
            status = self.view['tinh_trang']
            if status == 'Chưa duyệt' and path in self.manual:
                continue
            if status == 'Đã duyệt' and path not in self.manual:
                continue
            if status == 'Có nháp' and path not in self.drafts:
                continue
            rows.append(r)
        # Ưu tiên Rotten; sau khi Rotten đủ mục tiêu thì ưu tiên Fresh còn thiếu.
        counts = self.counts()
        labels = ['rotten', 'fresh'] if counts['rotten'] < self.target else ['fresh', 'rotten']
        return [r for label in labels for r in diverse_order([r for r in rows if r['nhan'] == label])]

    def confirm(self):
        """Chỉ gọi sau khi người dùng chấp thuận hộp thoại xác nhận."""
        with save_lock(self.splits / 'quality_grid_save.lock'):
            self.refresh_manual()  # Không ghi trùng nếu ảnh vừa được xác nhận ở cửa sổ khác.
            additions = [{'duong_dan': p, 'nhan': self.manifest[p]['nhan'], 'so_trai': n}
                         for p, n in self.drafts.items() if p not in self.manual]
            if additions:
                existing = self.manual_path.read_bytes() if self.manual_path.exists() else b''
                with self.manual_path.open('a', newline='', encoding='utf-8') as f:
                    if existing and not existing.endswith((b'\n', b'\r')):
                        f.write('\n')
                    writer = csv.DictWriter(f, fieldnames=FIELDS)
                    if not existing:
                        writer.writeheader()
                    writer.writerows(additions)
                    f.flush()
                    os.fsync(f.fileno())
            self.refresh_manual()
            self.drafts = {p: n for p, n in self.drafts.items() if p not in self.manual}
            self.save_progress()
            exported = self.export_if_ready()
        return len(additions), exported

    def export_if_ready(self):
        if any(n < self.target for n in self.counts().values()):
            return None
        fields = ['duong_dan', 'nhan', 'so_trai', 'sha256', 'nhom_nguon',
                  'ngay_chup_proxy', 'xac_minh', 'split']
        tmp = self.export_path.with_suffix('.tmp')
        with tmp.open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for path, human in sorted(self.manual.items()):
                if human['so_trai'] == '1':
                    source = self.manifest[path]
                    writer.writerow({'duong_dan': path, 'nhan': source['nhan'], 'so_trai': '1',
                        'sha256': source.get('sha256', ''), 'nhom_nguon': source.get('nhom_nguon', ''),
                        'ngay_chup_proxy': capture_date(path), 'xac_minh': 'thu_cong', 'split': ''})
        tmp.replace(self.export_path)
        return self.export_path

    def summary(self):
        pending = self.filtered_rows()
        first = pending[:PAGE_SIZE]
        return {'muc_tieu_moi_lop': self.target, 'mot_trai_da_xac_nhan': self.counts(),
                'tong_da_duyet': len(self.manual), 'nhap_chua_xac_nhan': len(self.drafts),
                'so_anh_theo_bo_loc': len(pending),
                'trang_dau': {key: dict(Counter(r[key] for r in first))
                              for key in ('nhan', 'ngay_chup', 'dieu_kien', 'de_xuat', 'ung_vien_hinh_hoc')},
                'duong_dan_trang_dau': [r['duong_dan'] for r in first]}


@lru_cache(maxsize=72)
def thumbnail(path, width, height):
    with Image.open(path) as image:
        image.draft('RGB', (600, 600))  # JPEG đọc bản nhỏ để chuyển trang nhanh hơn.
        image = ImageOps.exif_transpose(image).convert('RGB')
        image.thumbnail((width, height))
        return image.copy()


class ReviewGrid:
    def __init__(self, window, data):
        import tkinter as tk
        from tkinter import ttk
        self.tk, self.ttk = tk, ttk
        self.window, self.data = window, data
        self.selected, self.photos, self.visible = set(), [], []
        self.cards = {}
        self.values = {}
        window.title('TomatoVision – Duyệt thủ công 24 ảnh')
        width = min(1500, window.winfo_screenwidth() - 40)
        height = min(1000, window.winfo_screenheight() - 80)
        window.geometry(f'{width}x{height}')
        self.image_width = max(90, width // 6 - 30)
        self.image_height = max(40, (height - 230) // 4 - 94)
        window.protocol('WM_DELETE_WINDOW', self.close)
        self.stats = tk.StringVar()
        ttk.Label(window, textvariable=self.stats, font=('Segoe UI', 11, 'bold')).pack(pady=4)
        bar = ttk.Frame(window)
        bar.pack(fill='x', padx=8)
        self.filters = {}
        for key, title, values in [
            ('nhan', 'Lớp', ['Tất cả', 'Fresh', 'Rotten']),
            ('de_xuat', 'Đề xuất', ['Tất cả', '1', '2', '0', 'Chưa có']),
            ('tinh_trang', 'Trạng thái', ['Chưa duyệt', 'Có nháp', 'Đã duyệt', 'Tất cả']),
        ]:
            ttk.Label(bar, text=title).pack(side='left', padx=(6, 3))
            var = tk.StringVar(value=data.view[key] if data.view[key] in values else values[0])
            self.filters[key] = var
            combo = ttk.Combobox(bar, textvariable=var, values=values, state='readonly', width=12)
            combo.pack(side='left')
            combo.bind('<<ComboboxSelected>>', lambda event: self.change_filters())
        ttk.Button(bar, text='Chọn cả trang', command=self.select_page).pack(side='left', padx=5)
        ttk.Button(bar, text='Bỏ chọn', command=self.unselect).pack(side='left')
        batch = ttk.Frame(window)
        batch.pack(fill='x', padx=8, pady=4)
        ttk.Label(batch, text='Gán NHÁP cho ảnh được chọn:').pack(side='left')
        for n, title in COUNTS.items():
            ttk.Button(batch, text=f'{n}: {title}', command=lambda n=n: self.assign_selected(n)).pack(side='left', padx=3)
        ttk.Button(batch, text='Xóa nháp đã chọn', command=self.clear_selected).pack(side='left', padx=4)
        ttk.Button(batch, text='XÁC NHẬN nhãn nháp…', command=self.confirm).pack(side='right')
        ttk.Label(window, text='Click ảnh để chọn • Chọn 1/2/0 để lưu NHÁP • Nhấp đúp để phóng to • Chỉ nút XÁC NHẬN ghi nhãn thủ công').pack()
        self.grid = ttk.Frame(window)
        self.grid.pack(fill='both', expand=True, padx=6, pady=4)
        for c in range(6):
            self.grid.columnconfigure(c, weight=1, uniform='col')
        for r in range(4):
            self.grid.rowconfigure(r, weight=1, uniform='row')
        bottom = ttk.Frame(window)
        bottom.pack(fill='x', padx=8, pady=4)
        ttk.Button(bottom, text='← Trang trước', command=lambda: self.move(-1)).pack(side='left')
        ttk.Button(bottom, text='Trang sau →', command=lambda: self.move(1)).pack(side='left', padx=6)
        self.page_text = tk.StringVar()
        ttk.Label(bottom, textvariable=self.page_text).pack(side='left')
        ttk.Button(bottom, text='Làm mới nhãn đã lưu', command=self.reload).pack(side='right')
        self.notice = tk.StringVar(value='Nháp tự lưu, mở lại sẽ tiếp tục. Nhãn cũ được khóa. Ưu tiên Rotten và luân phiên ngày/điều kiện ảnh.')
        ttk.Label(window, textvariable=self.notice, wraplength=width - 20).pack(pady=3)
        self.render()
        if data.export_if_ready():
            self.notice.set('Đã đủ mục tiêu; danh sách ứng viên: ' + str(data.export_path))

    def update_stats(self):
        counts = self.data.counts()
        self.stats.set(f'Một trái đã xác nhận: Fresh {counts["fresh"]}/{self.data.target} | '
                       f'Rotten {counts["rotten"]}/{self.data.target} | '
                       f'Nháp: {len(self.data.drafts)} | Đang chọn: {len(self.selected)}')

    def render(self):
        from PIL import ImageTk
        for child in self.grid.winfo_children():
            child.destroy()
        self.photos.clear()
        self.cards.clear()
        self.values.clear()
        self.update_stats()
        rows = self.data.filtered_rows()
        last = max(0, (len(rows) - 1) // PAGE_SIZE)
        page = max(0, min(int(self.data.view['trang']), last))
        self.data.view['trang'] = page
        self.visible = rows[page * PAGE_SIZE:(page + 1) * PAGE_SIZE]
        self.selected.intersection_update(r['duong_dan'] for r in self.visible)
        self.page_text.set(f'Trang {page + 1}/{last + 1} • {len(rows)} ảnh • Nháp được giữ khi chuyển trang')
        for i, row in enumerate(self.visible):
            path = row['duong_dan']
            confirmed = self.data.manual.get(path)
            draft = self.data.drafts.get(path, '')
            background = '#cfe8ff' if path in self.selected else '#e0f2de' if confirmed else '#fff0c2' if draft else '#f3f3f3'
            card = self.tk.Frame(self.grid, bg=background, bd=1, relief='solid')
            card.grid(row=i // 6, column=i % 6, sticky='nsew', padx=2, pady=2)
            chosen = self.tk.BooleanVar(value=path in self.selected)
            self.cards[path] = (card, chosen)
            self.tk.Checkbutton(card, text=f'{page * 24 + i + 1} · {row["nhan"]} · {Path(path).name[:23]}',
                variable=chosen, bg=background, anchor='w', font=('Segoe UI', 8),
                command=lambda p=path: self.toggle(p), state='disabled' if confirmed else 'normal').pack(fill='x')
            try:
                photo = ImageTk.PhotoImage(thumbnail(str(self.data.root / 'data/raw' / path),
                                                     self.image_width, self.image_height))
                self.photos.append(photo)
                image = self.tk.Label(card, image=photo, bg=background)
            except (OSError, ValueError) as exc:
                image = self.tk.Label(card, text='Lỗi đọc ảnh: ' + str(exc)[:45], bg=background,
                                      height=3, wraplength=self.image_width)
            image.pack()
            image.bind('<Button-1>', lambda event, p=path: self.toggle(p))
            image.bind('<Double-Button-1>', lambda event, p=path: self.zoom(p))
            auto = row['de_xuat'] or 'chưa có'
            hint = f'Tự động: {auto}'
            if row['nhan'] == 'rotten' and row['ung_vien_hinh_hoc']:
                hint += f' · hình học {row["ung_vien_hinh_hoc"]}*'
            self.tk.Label(card, text=hint, bg=background, font=('Segoe UI', 8)).pack()
            self.tk.Label(card, text=f'{row["ngay_chup"]} · {row["dieu_kien"]}', bg=background,
                          font=('Segoe UI', 8)).pack()
            controls = self.tk.Frame(card, bg=background)
            controls.pack()
            if confirmed:
                self.tk.Label(controls, text='Đã xác nhận: ' + COUNTS[confirmed['so_trai']], bg=background).pack()
            else:
                value = self.tk.StringVar(value=draft or 'chua_chon')
                self.values[path] = value  # Giữ biến Tk sống; chưa chọn khác trạng thái 0.
                for n in COUNTS:
                    self.tk.Radiobutton(controls, text=n, value=n, variable=value, bg=background,
                        command=lambda p=path, n=n: self.assign([p], n)).pack(side='left')
                self.tk.Button(controls, text='🔍', command=lambda p=path: self.zoom(p), pady=0).pack(side='left')
        self.update_stats()
        self.data.save_progress()

    def toggle(self, path):
        if path in self.data.manual:
            return
        if path in self.selected:
            self.selected.remove(path)
        else:
            self.selected.add(path)
        self.paint_cards()

    def paint_cards(self):
        # Không tạo lại ảnh khi click/gán nháp: tránh nhấp nháy và giữ nhấp đúp.
        for p, (card, chosen) in self.cards.items():
            chosen.set(p in self.selected)
            if p in self.values:
                self.values[p].set(self.data.drafts.get(p, 'chua_chon'))
            bg = ('#cfe8ff' if p in self.selected else '#e0f2de' if p in self.data.manual
                  else '#fff0c2' if p in self.data.drafts else '#f3f3f3')
            def paint(widget):
                widget.configure(bg=bg)
                for child in widget.winfo_children():
                    paint(child)
            paint(card)
        self.update_stats()

    def select_page(self):
        self.selected = {r['duong_dan'] for r in self.visible if r['duong_dan'] not in self.data.manual}
        self.paint_cards()

    def unselect(self):
        self.selected.clear()
        self.paint_cards()

    def assign(self, paths, count):
        try:
            self.data.stage(paths, count)
            self.notice.set('Đã tự lưu nháp; chưa ghi vào quality_review.csv.')
            self.paint_cards()
        except (OSError, ValueError) as exc:
            self.error(exc)

    def assign_selected(self, count):
        if not self.selected:
            self.notice.set('Hãy chọn ảnh hoặc bấm Chọn cả trang trước khi gán hàng loạt.')
            return
        self.assign(sorted(self.selected), count)

    def clear_selected(self):
        for path in self.selected:
            self.data.drafts.pop(path, None)
        self.data.save_progress()
        if self.data.view['tinh_trang'] == 'Có nháp':
            self.render()
        else:
            self.paint_cards()

    def change_filters(self):
        self.data.view.update({key: var.get() for key, var in self.filters.items()})
        self.data.view['trang'] = 0
        self.selected.clear()
        self.render()

    def move(self, delta):
        self.data.view['trang'] += delta
        self.selected.clear()
        self.render()

    def reload(self):
        try:
            self.data.refresh_manual()
            self.data.drafts = {p: n for p, n in self.data.drafts.items() if p not in self.data.manual}
            self.selected.clear()
            self.render()
            if self.data.export_if_ready():
                self.notice.set('Đã xuất ứng viên sạch: ' + str(self.data.export_path))
        except (OSError, ValueError) as exc:
            self.error(exc)

    def confirm(self):
        from tkinter import messagebox
        if not self.data.drafts:
            self.notice.set('Chưa có nhãn nháp để xác nhận.')
            return
        counts = Counter((self.data.rows[p]['nhan'], n) for p, n in self.data.drafts.items())
        details = '\n'.join(f'{label}: ' + ', '.join(f'{COUNTS[n]}: {counts[label, n]}' for n in COUNTS)
                            for label in ('fresh', 'rotten'))
        if not messagebox.askyesno('Xác nhận thủ công',
            f'Xác nhận TOÀN BỘ {len(self.data.drafts)} nhãn nháp, kể cả trang khác?\n\n{details}\n\n'
            'Bạn đã tự kiểm tra các ảnh này? Nhãn đã xác nhận sẽ được khóa.', parent=self.window):
            return
        try:
            count, exported = self.data.confirm()
            self.selected.clear()
            self.render()
            self.notice.set(f'Đã thêm {count} nhãn thủ công. ' +
                            ('Đã xuất: ' + str(exported) if exported else
                             f'Chưa đủ {self.data.target} Fresh và {self.data.target} Rotten.'))
        except (OSError, ValueError) as exc:
            self.error(exc)

    def zoom(self, path):
        from PIL import ImageTk
        top = self.tk.Toplevel(self.window)
        top.title(Path(path).name + ' – xem ảnh, không tự xác nhận')
        top.geometry('1050x780')
        try:
            with Image.open(self.data.root / 'data/raw' / path) as image:
                original = ImageOps.exif_transpose(image).convert('RGB')
        except (OSError, ValueError) as exc:
            top.destroy()
            self.error(exc)
            return
        tools = self.ttk.Frame(top)
        tools.pack(fill='x')
        row = self.data.rows[path]
        self.ttk.Label(tools, text=f'{row["nhan"]} | auto={row["de_xuat"] or "chưa có"} | {path}').pack()
        body = self.ttk.Frame(top)
        body.pack(fill='both', expand=True)
        canvas = self.tk.Canvas(body, bg='#333333')
        xbar = self.ttk.Scrollbar(body, orient='horizontal', command=canvas.xview)
        ybar = self.ttk.Scrollbar(body, orient='vertical', command=canvas.yview)
        canvas.configure(xscrollcommand=xbar.set, yscrollcommand=ybar.set)
        xbar.pack(side='bottom', fill='x')
        ybar.pack(side='right', fill='y')
        canvas.pack(fill='both', expand=True)
        def show(scale):
            image = original.copy()
            if scale is None:
                image.thumbnail((980, 630))
            else:
                image = image.resize((max(1, int(original.width * scale)), max(1, int(original.height * scale))))
            canvas.photo = ImageTk.PhotoImage(image)
            canvas.delete('all')
            canvas.create_image(0, 0, image=canvas.photo, anchor='nw')
            canvas.configure(scrollregion=(0, 0, image.width, image.height))
        for title, scale in [('Vừa cửa sổ', None), ('50%', .5), ('100%', 1), ('200%', 2)]:
            self.ttk.Button(tools, text=title, command=lambda s=scale: show(s)).pack(side='left')
        for n in COUNTS:
            self.ttk.Button(tools, text=f'Nháp {n}: {COUNTS[n]}',
                command=lambda n=n: self.assign([path], n),
                state='disabled' if path in self.data.manual else 'normal').pack(side='left')
        show(None)

    def error(self, exc):
        from tkinter import messagebox
        messagebox.showerror('Không thể thực hiện', str(exc), parent=self.window)

    def close(self):
        try:
            self.data.save_progress()
            self.window.destroy()
        except OSError as exc:
            self.error(exc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', action='store_true', help='Thống kê và trang đầu; không ghi dữ liệu')
    parser.add_argument('--import-reviewed', type=Path,
        help='Nhập đủ 1.986 nhãn từ CSV đã được người dùng xác nhận duyệt thủ công; sao lưu rồi dừng')
    args = parser.parse_args()
    try:
        data = ReviewData()
        if args.import_reviewed:
            print(json.dumps(data.import_reviewed(args.import_reviewed), ensure_ascii=False, indent=2))
            return
        if args.summary:
            print(json.dumps(data.summary(), ensure_ascii=False, indent=2))
            return
        import tkinter as tk
        window = tk.Tk()
        ReviewGrid(window, data)
        window.mainloop()
    except (OSError, ValueError) as exc:
        parser.exit(1, f'Lỗi: {exc}\n')


if __name__ == '__main__':
    main()
