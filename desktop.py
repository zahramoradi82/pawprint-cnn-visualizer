"""Run this module with the project's Python interpreter."""

import ctypes
import math
import queue
import sys
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic
from tkinter import filedialog, ttk

import numpy as np
from PIL import Image, ImageDraw, ImageOps, ImageTk

from pet_model import FEATURE_LAYERS, PetClassifier, adjust_image, open_image


BG, HEADER, PANEL, WELL = '#081426', '#0f2341', '#10213b', '#09182d'
LINE, TEXT, MUTED = '#274465', '#f0f6ff', '#a4bbdc'
ACCENT, CAT, DOG, UNKNOWN = '#8fc0ff', '#c5b4ff', '#70ddc9', '#ffc58f'
ASSETS = Path(__file__).resolve().parent / 'assets'
NAMES = {'cat': 'گربه', 'dog': 'سگ', 'unknown': 'نامشخص'}
TINTS = {'cat': CAT, 'dog': DOG, 'unknown': UNKNOWN}


def load_font():
    if sys.platform == 'win32':
        add_font = ctypes.windll.gdi32.AddFontResourceExW
        loaded = [add_font(str(path), 0x10, None) for path in sorted((ASSETS / 'fonts').glob('*.ttf'))]
        if any(loaded):
            return 'Vazirmatn'
    return 'Segoe UI'


FONT = load_font()


def label(parent, text='', *, size=11, color=TEXT, bg=PANEL, bold=False, **kwargs):
    font = (FONT, size, 'bold' if bold else 'normal')
    return tk.Label(parent, text=text, font=font, fg=color, bg=bg, borderwidth=0, **kwargs)


def button(parent, text, command, primary=False):
    style = 'Primary.TButton' if primary else 'Quiet.TButton'
    return ttk.Button(parent, text=text, command=command, style=style, width=0, cursor='hand2')


def shape_image(size, radius, fill, outline=None, padding=0):
    width, height = size
    resolution = 3
    image = Image.new('RGBA', (width * resolution, height * resolution))
    bounds = (padding, padding, width - padding - 1, height - padding - 1)
    ImageDraw.Draw(image).rounded_rectangle(tuple(value * resolution for value in bounds),
                                           radius=radius * resolution, fill=fill,
                                           outline=outline, width=resolution)
    return ImageTk.PhotoImage(image.resize(size, Image.Resampling.LANCZOS))


def setup_styles(root):
    style = ttk.Style(root)
    style.theme_use('clam')
    style.configure('.', background=BG, foreground=TEXT)
    images = []

    def image(size, radius, fill, outline=None, padding=0):
        photo = shape_image(size, radius, fill, outline, padding)
        images.append(photo)
        return photo

    for name, background in [('Banner', HEADER), ('Card', PANEL)]:
        edge = f'{name}.border'
        style.element_create(edge, 'image', image((48, 48), 16, background, LINE), border=18, sticky='nsew')
        style.layout(f'{name}.TFrame', [(edge, {'sticky': 'nsew'})])
        style.configure(f'{name}.TFrame', background=BG)

    for name, background, normal, hover, pressed, padding in [
        ('Primary', HEADER, '#2d68d6', '#4179e3', '#2454b4', (21, 5)),
        ('Quiet', PANEL, '#152b49', '#203d64', '#0e203a', (13, 2)),
    ]:
        edge = f'{name}.button'
        style.element_create(edge, 'image', image((32, 32), 10, normal, '#497ac5'),
                             ('pressed', image((32, 32), 10, pressed, '#497ac5')),
                             ('active', image((32, 32), 10, hover, ACCENT)),
                             ('focus', image((32, 32), 10, normal, ACCENT)), border=11, sticky='nsew')
        style.layout(f'{name}.TButton', [(edge, {'sticky': 'nsew', 'children': [
            ('Button.padding', {'sticky': 'nsew', 'children': [('Button.label', {'sticky': 'nsew'})]})]})])
        style.configure(f'{name}.TButton', background=background, foreground=TEXT,
                        font=(FONT, 11, 'bold'), padding=padding)

    trough, thumb = 'Photo.Horizontal.Scale.trough', 'Photo.Horizontal.Scale.slider'
    style.element_create(trough, 'image', image((16, 8), 3, '#07182e', '#294a70'), border=5, sticky='ew')
    style.element_create(thumb, 'image', image((18, 18), 8, '#579cff', '#b6d9ff', 1),
                         ('active', image((18, 18), 8, '#98c6ff', '#e3efff', 1)))
    style.layout('Photo.Horizontal.TScale', [(trough, {'sticky': 'ew', 'children': [
        (thumb, {'side': 'left'})]})])
    style.configure('Photo.Horizontal.TScale', background=PANEL)
    return images


class PawLogo(tk.Canvas):
    def __init__(self, parent):
        super().__init__(parent, width=70, height=70, bg=HEADER, highlightthickness=0)
        self.tile = shape_image((70, 70), 19, '#17345a', '#416898')
        self.create_image(35, 35, image=self.tile)
        self.create_oval(11, 11, 59, 59, outline='#315481', width=1)
        self.create_arc(11, 11, 59, 59, start=30, extent=115, style='arc', outline='#5b8ccb', width=2)
        self.create_arc(11, 11, 59, 59, start=205, extent=75, style='arc', outline='#4380c6', width=2)
        for x, y, width, height in [(23, 30, 7, 9), (29, 23, 7, 10), (37, 23, 7, 10), (43, 30, 7, 9)]:
            self.create_oval(x, y, x + width, y + height, fill='#b7d9ff', outline='', tags='paw')
        self.create_polygon(35, 32, 31, 33, 27, 38, 26, 43, 29, 48, 35, 46, 41, 48, 44, 43, 43, 38, 39, 33,
                            smooth=True, fill='#83b9ff', outline='', tags='paw')
        self.spark = self.create_oval(0, 0, 0, 0, fill='#a4eeff', outline='')
        self.started = monotonic()
        self.offset = 0
        self.animate()

    def animate(self):
        time = monotonic() - self.started
        phase = time * math.tau / 4.5
        bob = math.sin(phase * 2) * 2
        self.move('paw', 0, bob - self.offset)
        self.offset = bob
        x, y = 35 + 24 * math.cos(phase), 35 + 24 * math.sin(phase)
        self.coords(self.spark, x - 2, y - 2, x + 2, y + 2)
        self.after(40 if self.winfo_ismapped() else 200, self.animate)


class ImagePreview(tk.Frame):
    def __init__(self, parent, title, *, resample=Image.Resampling.LANCZOS):
        super().__init__(parent, bg=PANEL)
        self.image = None
        self.photo = None
        self.resample = resample
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        label(self, title, size=11, color=TEXT, bold=True, anchor='e').grid(row=0, sticky='ew', pady=(0, 8))
        self.canvas = tk.Canvas(self, bg=WELL, width=220, height=215,
                                highlightthickness=1, highlightbackground=LINE)
        self.canvas.grid(row=1, sticky='nsew')
        self.canvas.bind('<Configure>', lambda _event: self.draw())

    def update_image(self, image):
        self.image = image
        self.draw()

    def draw(self):
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        if width < 24 or height < 24:
            return
        self.canvas.delete('all')
        if self.image is None:
            x, y = width / 2, height / 2 - 15
            self.canvas.create_rectangle(x - 24, y - 20, x + 24, y + 15, fill='#102847', outline='#325986')
            self.canvas.create_oval(x + 6, y - 13, x + 13, y - 6, fill='#81b7ff', outline='')
            self.canvas.create_polygon(x - 20, y + 12, x - 9, y - 3, x, y + 7, x + 8, y,
                                       x + 20, y + 12, fill='#416fa8', outline='')
            self.canvas.create_text(x, y + 36, text='پیش‌نمایش عکس', fill=MUTED, font=(FONT, 10))
            return
        thumbnail = ImageOps.contain(self.image, (width - 18, height - 18), self.resample)
        self.photo = ImageTk.PhotoImage(thumbnail)
        self.canvas.create_image(width / 2, height / 2, image=self.photo)


class ScoreBar(tk.Frame):
    def __init__(self, parent, title, color):
        super().__init__(parent, bg=PANEL)
        self.color = color
        self.value = None
        self.columnconfigure(1, weight=1)
        self.number = label(self, '—', color=TEXT, bold=True, anchor='w')
        self.number.grid(row=0, column=0, sticky='w')
        label(self, title, size=10, color=MUTED, anchor='e').grid(row=0, column=1, sticky='e')
        self.bar = tk.Canvas(self, height=8, bg=PANEL, highlightthickness=0)
        self.bar.grid(row=1, column=0, columnspan=2, sticky='ew', pady=(4, 0))
        self.bar.bind('<Configure>', lambda _event: self.draw())

    def update_score(self, value):
        self.value = value
        self.number.config(text=f'{value:.0%}' if value is not None else '—')
        self.draw()

    def draw(self):
        self.bar.delete('all')
        right = self.bar.winfo_width() - 3
        if right > 3:
            self.bar.create_line(3, 4, right, 4, width=5, capstyle='round', fill='#263f61')
            if self.value:
                self.bar.create_line(right - max(1, (right - 3) * self.value), 4, right, 4,
                                     width=5, capstyle='round', fill=self.color)


STAGES = {
    'input': ('ورودی تصویر', '224 × 224 × 3', 'عکس پس از تغییر اندازه به ۲۲۴ در ۲۲۴ و افزودن حاشیه در صورت نیاز. قبل از ورود به MobileNetV2 مقادیر پیکسل‌ها به بازهٔ منفی یک تا یک تبدیل می‌شن.'),
    'early': ('کانولوشن اول', '112 × 112 × 32', 'خروجی اولین کانولوشن بعد از تابع ReLU6. هر کانال پاسخ یکی از فیلترهای لایه رو در نقاط تصویر نشون می‌ده.'),
    'middle': ('بلوک میانی', '28 × 28 × 32', 'خروجی یکی از بلوک‌های MobileNetV2. شبکه در این نقطه ابعاد فضایی تصویر رو کم کرده و نمایش تازه‌ای از ویژگی‌ها ساخته.'),
    'deep': ('ویژگی نهایی', '7 × 7 × 1280', 'آخرین نقشه‌های ویژگی قبل از میانگین‌گیری. هر کانال فقط ۷ در ۷ مقداره و جزئیات مکانی کمتری از لایهٔ اول داره.'),
    'pool': ('میانگین‌گیری', '1280', 'از هر نقشهٔ ۷ در ۷ یک میانگین گرفته می‌شه. ۱۲۸۰ عدد حاصل فقط برای نمایش به شکل جدول ۳۲ در ۴۰ کنار هم چیده شدن.'),
    'species': ('سگ یا گربه', 'Sigmoid', 'طبقه‌بند آموزش‌دیدهٔ پروژه از بردار ویژگی، امتیاز سگ رو حساب می‌کنه. امتیاز گربه از کم کردن اون از یک به دست میاد.'),
    'support': ('شواهد مدل', 'ImageNet', 'شاخهٔ ازپیش‌آموزش‌دیدهٔ ImageNet میزان شواهد سگ یا گربه رو می‌سنجه. برنامه این امتیاز و امتیاز طبقه‌بند رو با هم بررسی می‌کنه تا نتیجهٔ نهایی یا «نامشخص» رو نمایش بده.'),
}


def activation_image(values):
    low, high = float(values.min()), float(values.max())
    intensity = np.zeros(values.shape, dtype=np.uint8)
    if high > low:
        intensity = ((values - low) * (255 / (high - low))).clip(0, 255).astype(np.uint8)
    return ImageOps.colorize(Image.fromarray(intensity), '#08152a', '#c4f4ff', mid='#4274df')


class NetworkView(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent, style='Card.TFrame', padding=(18, 12))
        self.snapshot = None
        self.stage = 'early'
        self.message = ''
        self.columnconfigure(0, weight=1)
        self.rowconfigure(3, weight=1)
        label(self, 'مسیر عکس در شبکهٔ عصبی', size=16, bold=True, anchor='e').grid(row=0, sticky='ew')
        label(self, 'برای دیدن خروجی، روی یکی از مرحله‌های مدل کلیک کن.', color=MUTED,
              anchor='e', size=10).grid(row=1, sticky='ew')
        self.diagram = tk.Canvas(self, height=132, bg=WELL, highlightthickness=1, highlightbackground=LINE,
                                 highlightcolor=ACCENT, takefocus=True, cursor='hand2')
        self.diagram.grid(row=2, sticky='ew', pady=(8, 10))
        self.diagram.bind('<Configure>', lambda _event: self.draw_diagram())
        self.diagram.bind('<Button-1>', self.select_from_diagram)
        self.diagram.bind('<Left>', lambda _event: self.step_stage(1))
        self.diagram.bind('<Right>', lambda _event: self.step_stage(-1))

        detail = tk.Frame(self, bg=PANEL)
        detail.grid(row=3, sticky='nsew')
        detail.columnconfigure(0, weight=1)
        detail.rowconfigure(0, weight=1)
        self.display = ImagePreview(detail, 'خروجی واقعی مرحله', resample=Image.Resampling.NEAREST)
        self.display.grid(row=0, column=0, sticky='nsew', padx=(0, 14))
        self.scores = tk.Frame(detail, bg=PANEL)
        self.scores.grid(row=0, column=0, sticky='nsew', padx=(0, 14))
        self.score_bars = [ScoreBar(self.scores, title, color) for title, color in
                           [('گربه', CAT), ('سگ', DOG), ('شواهد سگ یا گربه', ACCENT)]]
        for bar in self.score_bars:
            bar.pack(fill='x', pady=(9, 0), padx=8)
        self.final_label = label(self.scores, color=ACCENT, size=17, bold=True)
        self.final_label.pack(fill='x', pady=(12, 0))

        side = tk.Frame(detail, bg=PANEL, width=286)
        side.grid(row=0, column=1, sticky='ns')
        side.pack_propagate(False)
        self.stage_title = label(side, size=14, bold=True, anchor='e')
        self.stage_title.pack(fill='x')
        self.technical = label(side, color=ACCENT, size=10, anchor='w')
        self.technical.pack(fill='x')
        self.description = label(side, color=MUTED, size=10, wraplength=275, justify='right', anchor='e')
        self.description.pack(fill='x', pady=(5, 6))
        self.channels = tk.Frame(side, bg=PANEL)
        self.channels.pack(fill='x')
        self.channel_text = label(self.channels, color=TEXT, bold=True, size=10, anchor='e')
        self.channel_text.pack(fill='x')
        self.channel = tk.IntVar(value=1)
        self.slider = ttk.Scale(self.channels, variable=self.channel, from_=1, to=32,
                                orient='horizontal', style='Photo.Horizontal.TScale', command=self.show_channel)
        self.slider.pack(fill='x', pady=(1, 3))
        self.channel_scale = label(self.channels, color=MUTED, size=9, anchor='e')
        self.channel_scale.pack(fill='x')
        self.info = label(side, color=ACCENT, size=10, wraplength=275, justify='right', anchor='e')
        self.info.pack(fill='x', pady=(4, 0))
        self.update_snapshot(None, 'اول یک عکس انتخاب کن تا خروجی لایه‌ها نمایش داده بشه.')

    def draw_diagram(self):
        canvas = self.diagram
        canvas.delete('all')
        width = canvas.winfo_width()
        if width < 100:
            return
        pitch = (width - 20) / 6
        box = min(142, pitch - 18)
        x = lambda col: width - 10 - (col + .5) * pitch
        pipeline = tuple(STAGES)[:5]
        centers = {key: (x(col), 67) for col, key in enumerate(pipeline)}
        centers.update(species=(x(5), 36), support=(x(5), 98))
        edges = list(zip(pipeline, pipeline[1:]))
        edges.extend([('pool', 'species'), ('pool', 'support')])
        for source, target in edges:
            sx, sy = centers[source]
            tx, ty = centers[target]
            elbow = (sx + tx) / 2
            canvas.create_line(sx - box / 2, sy, elbow, sy, elbow, ty, tx + box / 2 + 3, ty,
                               width=2, fill='#5a85bb', arrow='last', arrowshape=(6, 8, 3))
        for key, (cx, cy) in centers.items():
            choice = key == self.stage
            title, shape, _ = STAGES[key]
            tag = f'stage:{key}'
            canvas.create_rectangle(cx - box / 2, cy - 25, cx + box / 2, cy + 25,
                                    fill='#224d82' if choice else '#122b4c',
                                    outline='#a2d4ff' if choice else '#38618f', width=2 if choice else 1, tags=tag)
            canvas.create_text(cx, cy - 8, text=title, fill=TEXT, font=(FONT, 10, 'bold'), tags=tag)
            canvas.create_text(cx, cy + 11, text=shape, fill=ACCENT, font=(FONT, 9), tags=tag)

    def select_from_diagram(self, _event):
        self.diagram.focus_set()
        for tag in self.diagram.gettags('current'):
            if tag.startswith('stage:'):
                self.select(tag.split(':', 1)[1])
                break

    def step_stage(self, direction):
        keys = tuple(STAGES)
        self.select(keys[(keys.index(self.stage) + direction) % len(keys)])
        return 'break'

    def select(self, stage):
        self.stage = stage
        self.channel.set(1)
        self.draw_diagram()
        self.update_details()

    def update_snapshot(self, snapshot, state=''):
        self.snapshot = snapshot
        self.message = state
        self.update_details()

    def update_details(self):
        title, shape, explanation = STAGES[self.stage]
        names = {'pool': 'global_average_pooling2d', 'species': 'cat_dog_head', 'support': 'predictions'}
        layer = FEATURE_LAYERS.get(self.stage, names.get(self.stage, 'RGB'))
        self.stage_title.config(text=title)
        self.technical.config(text=f'{layer}   ·   {shape}')
        self.description.config(text=explanation)
        self.info.config(text=self.message)
        self.channels.pack_forget()
        actual = self.snapshot
        if self.stage in ('species', 'support'):
            self.display.grid_remove()
            self.scores.grid()
            prediction = actual.prediction if actual else None
            for bar, value in zip(self.score_bars, (1 - prediction.dog_score, prediction.dog_score,
                                                   prediction.support) if prediction else (None,) * 3):
                bar.update_score(value)
            self.final_label.config(text=f'نتیجهٔ نهایی  ·  {NAMES[prediction.category]}' if prediction else '')
        else:
            self.scores.grid_remove()
            self.display.grid()
            if actual and self.stage in FEATURE_LAYERS:
                self.channels.pack(fill='x', before=self.info)
                self.slider.configure(to=actual.arrays[self.stage].shape[-1])
            self.show_channel()

    def show_channel(self, _value=None):
        if self.snapshot is None:
            self.display.update_image(None)
            return
        values = self.snapshot.arrays[self.stage]
        if self.stage == 'input':
            self.display.update_image(Image.fromarray(values))
        elif self.stage == 'pool':
            self.display.update_image(activation_image(values.reshape(32, 40)))
        else:
            index = min(round(self.slider.get()), values.shape[-1])
            plane = values[:, :, index - 1]
            self.channel_text.config(text=f'کانال {index} از {values.shape[-1]}')
            self.channel_scale.config(text=f'{plane.min():.2f}  →  {plane.max():.2f}')
            self.display.update_image(activation_image(plane))


class Desktop:
    def __init__(self, root):
        self.root = root
        self.image = None
        self.edited = None
        self.classifier = None
        self.revision = 0
        self.pending = None
        self.future = None
        self.inspect_future = None
        self.inspect_revision = -1
        self.network_visible = False
        self.replies = queue.Queue()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='inference')
        self.controls = {}
        self.labels = {}
        self.resetting = False
        self.build()
        root.bind('<Control-o>', lambda _event: self.choose())
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.after(100, self.poll)

    def build(self):
        root = self.root
        root.title('سگ یا گربه؟')
        root.configure(bg=BG)
        root.geometry('1160x740')
        root.minsize(870, 650)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)
        self.style_images = setup_styles(root)

        header = ttk.Frame(root, padding=(20, 15), style='Banner.TFrame')
        header.grid(row=0, column=0, sticky='ew', padx=22, pady=(19, 16))
        header.columnconfigure(1, weight=1)
        actions = tk.Frame(header, bg=HEADER)
        actions.grid(row=0, column=0, rowspan=2, sticky='w')
        button(actions, 'انتخاب عکس', self.choose, primary=True).pack(side='left')
        label(actions, 'Ctrl+O', bg=HEADER, color=MUTED, size=9).pack(side='left', padx=(10, 0))
        self.network_button = button(actions, 'شبکهٔ عصبی', self.toggle_network)
        self.network_button.pack(side='left', padx=(16, 0))
        label(header, 'سگ یا گربه؟', size=26, bold=True, bg=HEADER, anchor='se').grid(row=0, column=1, sticky='nsew')
        label(header, 'عکس رو انتخاب کن و تغییر پیش‌بینی رو ببین.', color=MUTED,
              bg=HEADER, anchor='ne').grid(row=1, column=1, sticky='nsew')
        self.logo = PawLogo(header)
        self.logo.grid(row=0, column=2, rowspan=2, padx=(14, 0), sticky='e')

        main = tk.Frame(root, bg=BG)
        main.grid(row=1, column=0, sticky='nsew', padx=22, pady=(0, 10))
        self.photo_page = main
        main.columnconfigure(0, weight=1)
        main.rowconfigure(0, weight=1)
        preview = ttk.Frame(main, padding=(18, 14), style='Card.TFrame')
        preview.grid(row=0, column=0, sticky='nsew', padx=(0, 14))
        preview.columnconfigure((0, 1), weight=1, uniform='photos')
        preview.rowconfigure(1, weight=1)
        workspace = tk.Frame(preview, bg=PANEL)
        workspace.grid(row=0, column=0, columnspan=2, sticky='ew', pady=(0, 10))
        label(workspace, 'مقایسهٔ عکس‌ها', size=15, bold=True, anchor='e').pack(side='right')
        self.file_name = label(workspace, '', color=MUTED, anchor='w', size=10)
        self.file_name.pack(side='left', fill='x', expand=True, padx=(0, 10))
        self.original_view = ImagePreview(preview, 'عکس اصلی')
        self.original_view.grid(row=1, column=0, sticky='nsew', padx=(0, 6))
        self.edited_view = ImagePreview(preview, 'تصویر ورودی مدل')
        self.edited_view.grid(row=1, column=1, sticky='nsew', padx=(6, 0))
        tk.Frame(preview, bg=LINE, height=1).grid(row=2, column=0, columnspan=2, sticky='ew', pady=(12, 0))
        button(preview, 'بازنشانی', self.reset).grid(row=3, column=0, sticky='w', pady=(9, 0))
        label(preview, 'تنظیم تصویر', size=12, bold=True, anchor='e').grid(row=3, column=1, sticky='e', pady=(9, 0))

        for row, (key, title, start, end, default, suffix) in enumerate([
            ('angle', 'چرخش', -90, 90, 0, '°'), ('brightness', 'روشنایی', 25, 175, 100, '%'),
            ('cover', 'پوشش مرکز', 0, 55, 0, '%'),
        ], start=4):
            control = tk.Frame(preview, bg=PANEL)
            control.grid(row=row, column=0, columnspan=2, sticky='ew', pady=(8, 0))
            control.columnconfigure(1, weight=1)
            self.controls[key] = tk.DoubleVar(value=default)
            self.labels[key] = (label(control, f'{default}{suffix}', color=ACCENT, width=5, anchor='w', bold=True), suffix)
            self.labels[key][0].grid(row=0, column=0, sticky='w')
            ttk.Scale(control, style='Photo.Horizontal.TScale', from_=start, to=end,
                      variable=self.controls[key], command=self.changed).grid(row=0, column=1, sticky='ew', padx=10)
            label(control, title, size=11, color=MUTED, width=10, anchor='e').grid(row=0, column=2, sticky='e')

        output = ttk.Frame(main, padding=(17, 14), style='Card.TFrame', width=294)
        output.grid(row=0, column=1, sticky='ns')
        output.grid_propagate(False)
        output.columnconfigure(0, weight=1)
        label(output, 'نتیجهٔ تشخیص', size=15, bold=True, anchor='e').grid(row=0, sticky='ew', pady=(0, 12))
        result_box = tk.Frame(output, bg=WELL, highlightthickness=1, highlightbackground=LINE, padx=10, pady=10)
        result_box.grid(row=1, sticky='ew')
        self.result = label(result_box, 'در انتظار عکس', size=20, color=ACCENT, bold=True, bg=WELL, justify='center')
        self.result.pack(fill='x', pady=(8, 4))
        self.note = label(result_box, 'برای شروع یک عکس انتخاب کن.', bg=WELL, color=MUTED, size=10,
                          wraplength=220, justify='center')
        self.note.pack(fill='x', pady=(0, 8))
        self.original_result = label(output, '', size=10, anchor='e', color=MUTED)
        self.original_result.grid(row=2, sticky='ew', pady=(9, 3))
        tk.Frame(output, bg=LINE, height=1).grid(row=3, sticky='ew', pady=(4, 12))
        label(output, 'امتیازهای مدل', size=12, bold=True, anchor='e').grid(row=4, sticky='ew')
        self.bars = [ScoreBar(output, title, tint) for title, tint in
                     [('گربه', CAT), ('سگ', DOG), ('شواهد سگ یا گربه', ACCENT)]]
        for row, bar in enumerate(self.bars, start=5):
            bar.grid(row=row, sticky='ew', pady=(12, 0))

        self.status = label(root, 'آماده برای انتخاب عکس', color=MUTED, bg=BG, size=10, anchor='e')
        self.status.grid(row=2, column=0, sticky='ew', padx=25, pady=(0, 10))
        self.network_page = NetworkView(root)
        self.network_page.grid(row=1, column=0, sticky='nsew', padx=22, pady=(0, 10))
        self.network_page.grid_remove()

    def toggle_network(self):
        self.network_visible = not self.network_visible
        if self.network_visible:
            self.photo_page.grid_remove()
            self.network_page.grid()
            self.network_button.config(text='مقایسهٔ عکس‌ها')
            if self.pending is None:
                self.request_inspection()
        else:
            self.network_page.grid_remove()
            self.photo_page.grid()
            self.network_button.config(text='شبکهٔ عصبی')

    def choose(self):
        path = filedialog.askopenfilename(title='انتخاب عکس', filetypes=[
            ('Images', '*.jpg *.jpeg *.png *.webp *.bmp *.gif *.tiff'), ('All files', '*.*')])
        if path:
            self.load_photo(path)

    def load_photo(self, path):
        try:
            self.image = open_image(path)
        except (OSError, ValueError, Image.DecompressionBombError):
            self.status.config(text='این فایل باز نشد. یک عکس خوانا انتخاب کن.', fg=UNKNOWN)
            return False
        name = Path(path).name
        self.file_name.config(text=name if len(name) <= 68 else f'{name[:55]}…{name[-10:]}')
        self.original_view.update_image(self.image)
        self.reset()
        return True

    def reset(self):
        self.resetting = True
        for key, value in [('angle', 0), ('brightness', 100), ('cover', 0)]:
            self.controls[key].set(value)
        self.resetting = False
        self.changed()

    def changed(self, _value=None):
        if self.resetting:
            return
        values = {key: round(control.get()) for key, control in self.controls.items()}
        for key, (readout, suffix) in self.labels.items():
            readout.config(text=f'{values[key]}{suffix}')
        if self.image is None:
            return
        self.revision += 1
        self.edited = adjust_image(self.image, **values)
        self.edited_view.update_image(self.edited)
        if self.pending is not None:
            self.root.after_cancel(self.pending)
        if self.future is not None:
            self.future.cancel()
        if self.inspect_future is not None:
            self.inspect_future.cancel()
        self.network_page.update_snapshot(None, 'در حال آماده‌کردن خروجی لایه‌ها…')
        self.result.config(text='در حال بررسی', fg=ACCENT, font=(FONT, 19, 'bold'))
        self.note.config(text='مدل در حال بررسی ورودی است.')
        self.original_result.config(text='پیش‌بینی عکس اصلی  —')
        for bar in self.bars:
            bar.update_score(None)
        self.status.config(text='در حال پردازش تصویر…', fg=MUTED)
        self.pending = self.root.after(180, self.submit)

    def submit(self):
        self.pending = None
        self.future = self.worker.submit(self.infer, self.revision, self.image, self.edited)
        if self.network_visible:
            self.request_inspection()

    def request_inspection(self):
        if self.edited is not None and self.inspect_revision != self.revision:
            self.inspect_revision = self.revision
            self.inspect_future = self.worker.submit(self.inspect, self.revision, self.edited)

    def get_classifier(self):
        if self.classifier is None:
            self.classifier = PetClassifier()
        return self.classifier

    def infer(self, revision, original, edited):
        try:
            result = self.get_classifier().predict([original, edited])
            self.replies.put((revision, 'prediction', result, None))
        except Exception as error:
            self.replies.put((revision, 'prediction', None, error))

    def inspect(self, revision, edited):
        try:
            result = self.get_classifier().inspect(edited)
            self.replies.put((revision, 'inspection', result, None))
        except Exception as error:
            self.replies.put((revision, 'inspection', None, error))

    def poll(self):
        while not self.replies.empty():
            revision, kind, result, error = self.replies.get_nowait()
            if revision != self.revision:
                continue
            if kind == 'inspection':
                if error is not None:
                    print(f'Inspection error: {error}', flush=True)
                    self.inspect_revision = -1
                    self.network_page.update_snapshot(None, 'نمای لایه‌ها آماده نشد. جزئیات خطا در پنجرهٔ اجراست.')
                else:
                    self.network_page.update_snapshot(result)
                continue
            if error is not None:
                print(f'Model error: {error}', flush=True)
                self.result.config(text='خطا در اجرا', fg=UNKNOWN)
                self.note.config(text='مدل بارگذاری نشد. جزئیات خطا در پنجرهٔ اجرای برنامه آمده است.')
                self.status.config(text='خطا در بارگذاری یا اجرای مدل', fg=UNKNOWN)
            else:
                self.render_result(*result)
        self.root.after(80, self.poll)

    def render_result(self, original, edited):
        category = edited.category
        self.result.config(text=NAMES[category], fg=TINTS[category], font=(FONT, 27, 'bold'))
        self.note.config(text='شواهد کافی برای تشخیص سگ یا گربه پیدا نشد.' if category == 'unknown'
                         else 'پیش‌بینی مدل برای تصویر سمت راست')
        self.original_result.config(text=f'پیش‌بینی عکس اصلی  ·  {NAMES[original.category]}')
        species_scores = (1 - edited.dog_score, edited.dog_score) if category != 'unknown' else (None, None)
        for bar, score in zip(self.bars, (*species_scores, edited.support)):
            bar.update_score(score)
        self.status.config(text='پیش‌بینی کامل شد', fg=MUTED)

    def close(self):
        self.worker.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


if __name__ == '__main__':
    window = tk.Tk()
    Desktop(window)
    window.mainloop()
