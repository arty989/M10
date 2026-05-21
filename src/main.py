import tkinter as tk
from tkinter import ttk, messagebox
from dataclasses import dataclass
from typing import Tuple

import numpy as np

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


def sinc(x):
    return np.where(np.abs(x) < 1e-12, 1.0, np.sin(x) / x)


@dataclass
class Params:
    wavelength_nm: float
    slit_distance_mm: float
    slit_width_mm: float
    screen_distance_m: float
    screen_width_mm: float
    spectrum_width_nm: float
    source_size_mm: float
    source_distance_m: float
    points: int
    spectrum_points: int
    source_points: int


def gaussian_weights(x, sigma):
    if sigma <= 0:
        w = np.zeros_like(x)
        w[len(w) // 2] = 1.0
        return w
    w = np.exp(-0.5 * (x / sigma) ** 2)
    s = np.sum(w)
    if s == 0:
        return np.ones_like(x) / len(x)
    return w / s


def get_axis(screen_width_mm, points):
    return np.linspace(-screen_width_mm / 2, screen_width_mm / 2, points) * 1e-3


def point_intensity(x, wavelength, a, b, L, phase_shift=0.0):
    """Картина от двух щелей с дифракционной огибающей."""
    beta = np.pi * b * x / (wavelength * L)
    envelope = sinc(beta) ** 2
    phase = 2 * np.pi * a * x / (wavelength * L) + phase_shift
    return envelope * (1.0 + np.cos(phase))


def calculate_pattern(p: Params, mode: str) -> Tuple[np.ndarray, np.ndarray, dict]:
    x = get_axis(p.screen_width_mm, p.points)

    lam0 = p.wavelength_nm * 1e-9
    a = p.slit_distance_mm * 1e-3
    b = p.slit_width_mm * 1e-3
    L = p.screen_distance_m

    if mode == "mono":
        wavelengths = np.array([lam0])
        wavelength_weights = np.array([1.0])
        sources = np.array([0.0])
        source_weights = np.array([1.0])
    elif mode == "quasi":
        n = max(3, int(p.spectrum_points))
        sigma = max(p.spectrum_width_nm * 1e-9 / 2.355, 1e-15)
        wavelengths = np.linspace(lam0 - 3 * sigma, lam0 + 3 * sigma, n)
        wavelengths = wavelengths[wavelengths > 1e-9]
        wavelength_weights = gaussian_weights(wavelengths - lam0, sigma)
        sources = np.array([0.0])
        source_weights = np.array([1.0])
    else:
        n_l = max(3, int(p.spectrum_points))
        sigma = max(p.spectrum_width_nm * 1e-9 / 2.355, 1e-15)
        wavelengths = np.linspace(lam0 - 3 * sigma, lam0 + 3 * sigma, n_l)
        wavelengths = wavelengths[wavelengths > 1e-9]
        wavelength_weights = gaussian_weights(wavelengths - lam0, sigma)

        n_s = max(3, int(p.source_points))
        half = p.source_size_mm * 1e-3 / 2
        sources = np.linspace(-half, half, n_s)
        source_weights = np.ones_like(sources) / len(sources)

    I = np.zeros_like(x)

    for lam, wl_w in zip(wavelengths, wavelength_weights):
        for s, sw in zip(sources, source_weights):
            theta = s / p.source_distance_m
            phase_shift = 2 * np.pi * a * theta / lam
            I += wl_w * sw * point_intensity(x, lam, a, b, L, phase_shift)

    I = I / max(np.max(I), 1e-15)

    center_region = np.abs(x) < 0.35 * np.max(np.abs(x))
    I_center = I[center_region]
    I_max = float(np.max(I_center))
    I_min = float(np.min(I_center))
    visibility = (I_max - I_min) / (I_max + I_min + 1e-15)
    fringe_period = lam0 * L / a

    info = {
        "period_mm": fringe_period * 1e3,
        "visibility": visibility,
        "i_max": I_max,
        "i_min": I_min,
        "lambda_nm": p.wavelength_nm,
        "mode": mode
    }
    return x, I, info


def build_image(I, rows=120):
    y = np.linspace(-1.0, 1.0, rows)
    vertical = np.exp(-3.5 * y[:, None] ** 2)
    img = vertical * I[None, :]
    return img


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Интерференция в схеме Юнга")
        self.geometry("1360x820")
        self.minsize(1180, 720)
        self.configure(bg="#303030")

        self.mode = tk.StringVar(value="mono")
        self.entries = {}

        self._build_left_panel()
        self._build_figure()
        self.reset_values()
        self.simulate()

    def _build_left_panel(self):
        panel = ttk.Frame(self)
        panel.pack(side=tk.LEFT, fill=tk.Y, padx=8, pady=8)

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background="#303030")
        style.configure("TLabelframe", background="#303030", foreground="#eeeeee")
        style.configure("TLabelframe.Label", background="#303030", foreground="#eeeeee")
        style.configure("TLabel", background="#303030", foreground="#eeeeee")
        style.configure("TButton", background="#5d5865", foreground="#eeeeee")
        style.configure("TRadiobutton", background="#303030", foreground="#eeeeee")
        style.configure("TEntry", fieldbackground="#f7f7f7")

        box = ttk.LabelFrame(panel, text="Параметры")
        box.pack(fill=tk.X)

        fields = [
            ("lambda", "λ, нм"),
            ("a", "a, мм"),
            ("b", "b, мм"),
            ("L", "L, м"),
            ("screen", "экран, мм"),
            ("d_lambda", "Δλ, нм"),
            ("source", "s, мм"),
            ("source_L", "L источника, м"),
        ]

        for i, (key, label) in enumerate(fields):
            ttk.Label(box, text=label, width=13).grid(row=i, column=0, padx=8, pady=3, sticky="w")
            e = ttk.Entry(box, width=15)
            e.grid(row=i, column=1, padx=8, pady=3)
            self.entries[key] = e

        calc_box = ttk.LabelFrame(panel, text="Расчетная сетка")
        calc_box.pack(fill=tk.X, pady=(8, 0))

        calc_fields = [
            ("points", "points"),
            ("sp_points", "λ точек"),
            ("src_points", "ист. точек"),
        ]

        for i, (key, label) in enumerate(calc_fields):
            ttk.Label(calc_box, text=label, width=13).grid(row=i, column=0, padx=8, pady=3, sticky="w")
            e = ttk.Entry(calc_box, width=15)
            e.grid(row=i, column=1, padx=8, pady=3)
            self.entries[key] = e

        mode_box = ttk.LabelFrame(panel, text="Режим")
        mode_box.pack(fill=tk.X, pady=(8, 0))
        ttk.Radiobutton(mode_box, text="точечный монохроматический", variable=self.mode,
                        value="mono").pack(anchor="w", padx=8, pady=2)
        ttk.Radiobutton(mode_box, text="квазимонохроматический", variable=self.mode,
                        value="quasi").pack(anchor="w", padx=8, pady=2)
        ttk.Radiobutton(mode_box, text="протяженный источник", variable=self.mode,
                        value="extended").pack(anchor="w", padx=8, pady=2)

        ttk.Button(panel, text="Моделировать", command=self.simulate).pack(fill=tk.X, pady=(12, 0))
        ttk.Button(panel, text="Перебор параметра", command=self.sweep).pack(fill=tk.X, pady=6)
        ttk.Button(panel, text="Сбросить", command=self.reset_and_simulate).pack(fill=tk.X)

        result_box = ttk.LabelFrame(panel, text="Результат")
        result_box.pack(fill=tk.BOTH, expand=True, pady=(8, 0))

        self.result = tk.Text(result_box, height=9, width=38, bg="#3c3c3c", fg="#eeeeee",
                              relief=tk.FLAT, bd=0, wrap=tk.WORD)
        self.result.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

    def _build_figure(self):
        self.fig = Figure(figsize=(9.4, 7.4), dpi=100)
        self.ax1 = self.fig.add_subplot(3, 1, 1)
        self.ax2 = self.fig.add_subplot(3, 1, 2)
        self.ax3 = self.fig.add_subplot(3, 1, 3)
        self.fig.tight_layout(pad=2.0)

        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=6, pady=6)

    def reset_values(self):
        values = {
            "lambda": "550",
            "a": "0.25",
            "b": "0.04",
            "L": "1.5",
            "screen": "20",
            "d_lambda": "0",
            "source": "0",
            "source_L": "1",
            "points": "2500",
            "sp_points": "31",
            "src_points": "31",
        }
        for key, val in values.items():
            self.entries[key].delete(0, tk.END)
            self.entries[key].insert(0, val)
        self.mode.set("mono")

    def reset_and_simulate(self):
        self.reset_values()
        self.simulate()

    def read_params(self):
        try:
            p = Params(
                wavelength_nm=float(self.entries["lambda"].get()),
                slit_distance_mm=float(self.entries["a"].get()),
                slit_width_mm=float(self.entries["b"].get()),
                screen_distance_m=float(self.entries["L"].get()),
                screen_width_mm=float(self.entries["screen"].get()),
                spectrum_width_nm=float(self.entries["d_lambda"].get()),
                source_size_mm=float(self.entries["source"].get()),
                source_distance_m=float(self.entries["source_L"].get()),
                points=int(float(self.entries["points"].get())),
                spectrum_points=int(float(self.entries["sp_points"].get())),
                source_points=int(float(self.entries["src_points"].get())),
            )
        except ValueError:
            raise ValueError("Проверьте корректность введенных чисел")

        if not (380 <= p.wavelength_nm <= 750):
            raise ValueError("λ должна быть в видимом диапазоне 380...750 нм")
        if p.slit_distance_mm <= 0 or p.slit_width_mm <= 0:
            raise ValueError("Размеры щелей должны быть положительными")
        if p.screen_distance_m <= 0 or p.source_distance_m <= 0:
            raise ValueError("Расстояния должны быть положительными")
        if p.points < 200 or p.points > 20000:
            raise ValueError("points должно быть от 200 до 20000")
        if p.spectrum_points < 1 or p.source_points < 1:
            raise ValueError("Количество точек усреднения должно быть положительным")
        return p

    def simulate(self):
        try:
            p = self.read_params()
            x, I, info = calculate_pattern(p, self.mode.get())
        except Exception as e:
            messagebox.showerror("Ошибка", str(e))
            return

        for ax in (self.ax1, self.ax2, self.ax3):
            ax.clear()

        self.ax1.plot(x * 1e3, I)
        self.ax1.set_title("Распределение интенсивности I(x)")
        self.ax1.set_xlabel("x, мм")
        self.ax1.set_ylabel("I/Imax")
        self.ax1.grid(True)

        img = build_image(I)
        self.ax2.imshow(img, extent=[x[0] * 1e3, x[-1] * 1e3, -1, 1],
                        aspect="auto", cmap="gray", vmin=0, vmax=1)
        self.ax2.set_title("Интерференционная картина на экране")
        self.ax2.set_xlabel("x, мм")
        self.ax2.set_yticks([])

        if self.mode.get() == "quasi":
            lam0 = p.wavelength_nm
            sigma = max(p.spectrum_width_nm / 2.355, 1e-12)
            lam = np.linspace(lam0 - 3 * sigma, lam0 + 3 * sigma, 200)
            w = gaussian_weights(lam - lam0, sigma)
            self.ax3.plot(lam, w / max(np.max(w), 1e-15))
            self.ax3.set_title("Спектр источника")
            self.ax3.set_xlabel("λ, нм")
            self.ax3.set_ylabel("отн. вес")
            self.ax3.grid(True)
        elif self.mode.get() == "extended":
            half = p.source_size_mm / 2
            src = np.linspace(-half, half, 100)
            self.ax3.plot(src, np.ones_like(src))
            self.ax3.set_title("Протяженный источник")
            self.ax3.set_xlabel("координата источника, мм")
            self.ax3.set_ylabel("отн. яркость")
            self.ax3.grid(True)
        else:
            fringe_x = np.arange(-5, 6) * info["period_mm"]
            self.ax3.vlines(fringe_x, 0, 1)
            self.ax3.set_xlim(x[0] * 1e3, x[-1] * 1e3)
            self.ax3.set_ylim(0, 1.1)
            self.ax3.set_title("Положения максимумов")
            self.ax3.set_xlabel("x, мм")
            self.ax3.set_ylabel("max")
            self.ax3.grid(True)

        self.fig.tight_layout(pad=2.0)
        self.canvas.draw()

        if self.mode.get() == "mono":
            mode_text = "Монохроматический точечный источник"
        elif self.mode.get() == "quasi":
            mode_text = "Квазимонохроматический источник"
        else:
            mode_text = "Протяженный источник"

        self.result.delete("1.0", tk.END)
        self.result.insert(tk.END,
                           f"{mode_text}\n"
                           f"Период полос Δx ≈ {info['period_mm']:.4f} мм\n"
                           f"Видность V = {info['visibility']:.4f}\n"
                           f"Imax = {info['i_max']:.4f}\n"
                           f"Imin = {info['i_min']:.4f}\n\n"
                           f"При росте Δλ или размера источника\n"
                           f"полосы размываются, видность падает.")

    def sweep(self):
        try:
            p = self.read_params()
        except Exception as e:
            messagebox.showerror("Ошибка", str(e))
            return

        mode = self.mode.get()

        if mode == "mono":
            values = np.linspace(0.08, 0.8, 35)
            xlabel = "a, мм"
            title = "Видность и период полос при изменении a"
        elif mode == "quasi":
            values = np.linspace(0.0, 120.0, 35)
            xlabel = "Δλ, нм"
            title = "Видность при увеличении ширины спектра"
        else:
            values = np.linspace(0.0, 2.0, 35)
            xlabel = "s, мм"
            title = "Видность при увеличении размера источника"

        vis = []
        period = []

        for v in values:
            pp = Params(**p.__dict__)
            if mode == "mono":
                pp.slit_distance_mm = float(v)
            elif mode == "quasi":
                pp.spectrum_width_nm = float(v)
            else:
                pp.source_size_mm = float(v)

            _, _, info = calculate_pattern(pp, mode)
            vis.append(info["visibility"])
            period.append(info["period_mm"])

        for ax in (self.ax1, self.ax2, self.ax3):
            ax.clear()

        self.ax1.plot(values, vis, marker="o")
        self.ax1.set_title(title)
        self.ax1.set_xlabel(xlabel)
        self.ax1.set_ylabel("V")
        self.ax1.grid(True)

        self.ax2.plot(values, period)
        self.ax2.set_title("Период интерференционных полос")
        self.ax2.set_xlabel(xlabel)
        self.ax2.set_ylabel("Δx, мм")
        self.ax2.grid(True)

        self.ax3.set_title("Перебор завершён")
        self.ax3.text(0.05, 0.55,
                      "Верхний график показывает контрастность картины.\n"
                      "Средний график показывает изменение периода полос.",
                      transform=self.ax3.transAxes, fontsize=12)
        self.ax3.set_xticks([])
        self.ax3.set_yticks([])

        self.fig.tight_layout(pad=2.0)
        self.canvas.draw()

        self.result.delete("1.0", tk.END)
        self.result.insert(tk.END,
                           f"Перебор завершён\n"
                           f"Режим: {mode}\n"
                           f"Минимальная видность: {min(vis):.4f}\n"
                           f"Максимальная видность: {max(vis):.4f}\n\n"
                           f"По графику видно, как выбранный\n"
                           f"параметр влияет на контрастность полос.")


if __name__ == "__main__":
    App().mainloop()
