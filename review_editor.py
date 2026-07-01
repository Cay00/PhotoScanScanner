from __future__ import annotations

import tkinter as tk
from dataclasses import dataclass
from tkinter import ttk

import cv2
import numpy as np

from extractor import PhotoRegion
from geometry import order_corners, rectify_photo

THEME = {
    "bg": "#1e1e1e",
    "panel": "#252526",
    "fg": "#ffffff",
    "button": "#3c3c3c",
    "button_active": "#4a4a4a",
    "button_pressed": "#2d2d2d",
    "accent": "#0078d4",
    "selected_quad": "#00ff66",
    "unselected_quad": "#ffaa00",
    "margin_selected": "#00bfff",
    "margin_unselected": "#6688aa",
    "text_index": "#ff3333",
}

MARGIN_DEBOUNCE_MS = 75


def _rotate_quad(quad: np.ndarray, angle_degrees: float) -> np.ndarray:
    center = quad.mean(axis=0)
    radians = np.radians(angle_degrees)
    cosine = np.cos(radians)
    sine = np.sin(radians)
    rotation = np.array([[cosine, -sine], [sine, cosine]], dtype=np.float32)
    return ((quad - center) @ rotation.T + center).astype(np.float32)


def _quad_from_rect(center: np.ndarray, width: float, height: float, angle_degrees: float) -> np.ndarray:
    rect = ((float(center[0]), float(center[1])), (float(width), float(height)), float(angle_degrees))
    return order_corners(cv2.boxPoints(rect).astype(np.float32))


def _rect_params(quad: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    ordered = order_corners(quad)
    center, (width, height), angle = cv2.minAreaRect(ordered)
    return np.array(center, dtype=np.float32), float(width), float(height), float(angle)


def _resize_quad(quad: np.ndarray, delta_width: float = 0.0, delta_height: float = 0.0) -> np.ndarray:
    center, width, height, angle = _rect_params(quad)
    width = max(10.0, width + delta_width)
    height = max(10.0, height + delta_height)
    return _quad_from_rect(center, width, height, angle)


def _translate_quad(quad: np.ndarray, delta: np.ndarray) -> np.ndarray:
    return (quad + delta).astype(np.float32)


def _expand_quad_margins(quad: np.ndarray, margin_x: float, margin_y: float) -> np.ndarray:
    center, width, height, angle = _rect_params(quad)
    return _quad_from_rect(center, width + 2 * margin_x, height + 2 * margin_y, angle)


def _point_to_segment_distance(point: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
    segment = end - start
    length_sq = float(np.dot(segment, segment))
    if length_sq <= 1e-9:
        return float(np.linalg.norm(point - start))

    projection = float(np.dot(point - start, segment) / length_sq)
    projection = max(0.0, min(1.0, projection))
    closest = start + segment * projection
    return float(np.linalg.norm(point - closest))


def _quad_hit_distance(point: np.ndarray, quad: np.ndarray) -> float:
    ordered = order_corners(quad)
    polygon = ordered.astype(np.int32).reshape(-1, 1, 2)
    if cv2.pointPolygonTest(polygon, (float(point[0]), float(point[1])), False) >= 0:
        return 0.0

    distances = []
    for index in range(4):
        start = ordered[index]
        end = ordered[(index + 1) % 4]
        distances.append(_point_to_segment_distance(point, start, end))
    return min(distances)


def _fit_scale(width: int, height: int, max_width: int = 1200, max_height: int = 900) -> float:
    return min(max_width / width, max_height / height, 1.0)


def _photo_image_from_bgr(image: np.ndarray) -> tk.PhotoImage:
    rgb = np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    height, width = rgb.shape[:2]
    header = f"P6 {width} {height} 255 ".encode("ascii")
    return tk.PhotoImage(data=header + rgb.tobytes(), format="ppm")


def _clone_region(region: PhotoRegion) -> PhotoRegion:
    return PhotoRegion(
        corners=region.corners.copy(),
        crop_margin_x=region.crop_margin_x,
        crop_margin_y=region.crop_margin_y,
    )


def _clone_regions(regions: list[PhotoRegion]) -> list[PhotoRegion]:
    return [_clone_region(region) for region in regions]


@dataclass
class ReviewResult:
    regions: list[PhotoRegion] | None = None
    auto_all_remaining: bool = False


@dataclass
class _EditorState:
    regions: list[PhotoRegion]
    selected_index: int = 0
    scan_zoom: float = 1.0
    preview_zoom: float = 1.0


class ScanReviewEditor:
    def __init__(self, image: np.ndarray, regions: list[PhotoRegion], title: str, default_crop_margin: int):
        if not regions:
            raise ValueError("Edytor wymaga co najmniej jednego obszaru.")

        self.image = image
        self.title = title
        self.base_scale = _fit_scale(image.shape[1], image.shape[0])
        self.root = tk.Tk()
        self.root.title(f"Korekta obszarów: {title}")
        self.root.protocol("WM_DELETE_WINDOW", self._cancel)
        self._setup_theme()

        normalized_regions: list[PhotoRegion] = []
        for region in regions:
            normalized_regions.append(
                PhotoRegion(
                    corners=order_corners(region.corners).astype(np.float32),
                    crop_margin_x=default_crop_margin if region.crop_margin_x is None else int(region.crop_margin_x),
                    crop_margin_y=default_crop_margin if region.crop_margin_y is None else int(region.crop_margin_y),
                )
            )

        self.state = _EditorState(regions=normalized_regions)
        self._initial_regions = _clone_regions(normalized_regions)
        self.result: ReviewResult | None = None
        self.status_var = tk.StringVar()
        self.margin_x_var = tk.IntVar(value=default_crop_margin)
        self.margin_y_var = tk.IntVar(value=default_crop_margin)

        self._extracted_np_cache: dict[int, np.ndarray] = {}
        self._scan_bg_cache_key: tuple | None = None
        self._preview_cache_key: tuple | None = None
        self._margin_debounce_id: str | None = None
        self._syncing_controls = False
        self._preview_display_size: tuple[int, int, float, float] = (0, 0, 0.0, 0.0)
        self.scan_photo: tk.PhotoImage | None = None
        self.preview_photo: tk.PhotoImage | None = None

        self._drag_mode: str | None = None
        self._drag_start_image: np.ndarray | None = None

        self._build_layout()
        self._sync_controls_from_selection()
        self._render(scan_image=True, scan_overlays=True, preview_image=True, preview_overlays=True)

    def _setup_theme(self) -> None:
        self.root.configure(bg=THEME["bg"])

        style = ttk.Style(self.root)
        style.theme_use("clam")

        style.configure(".", background=THEME["bg"], foreground=THEME["fg"], font=("Segoe UI", 10))
        style.configure("TFrame", background=THEME["bg"])
        style.configure("Panel.TFrame", background=THEME["panel"])
        style.configure("TLabel", background=THEME["bg"], foreground=THEME["fg"])
        style.configure("Panel.TLabel", background=THEME["panel"], foreground=THEME["fg"])
        style.configure(
            "Heading.TLabel",
            background=THEME["panel"],
            foreground=THEME["fg"],
            font=("Segoe UI", 11, "bold"),
        )
        style.configure(
            "Status.TLabel",
            background=THEME["bg"],
            foreground=THEME["fg"],
            font=("Segoe UI", 9),
        )
        style.configure(
            "TButton",
            background=THEME["button"],
            foreground=THEME["fg"],
            borderwidth=1,
            focusthickness=1,
            focuscolor=THEME["accent"],
            padding=(8, 4),
        )
        style.map(
            "TButton",
            background=[("active", THEME["button_active"]), ("pressed", THEME["button_pressed"])],
            foreground=[("disabled", "#888888")],
        )
        style.configure(
            "Accent.TButton",
            background=THEME["accent"],
            foreground=THEME["fg"],
        )
        style.map(
            "Accent.TButton",
            background=[("active", "#1a86df"), ("pressed", "#005a9e")],
        )
        style.configure(
            "TScale",
            background=THEME["panel"],
            troughcolor=THEME["bg"],
            bordercolor=THEME["panel"],
            lightcolor=THEME["button"],
            darkcolor=THEME["button"],
        )
        style.configure(
            "Horizontal.TScrollbar",
            background=THEME["panel"],
            troughcolor=THEME["bg"],
            bordercolor=THEME["panel"],
            arrowcolor=THEME["fg"],
        )
        style.configure(
            "Vertical.TScrollbar",
            background=THEME["panel"],
            troughcolor=THEME["bg"],
            bordercolor=THEME["panel"],
            arrowcolor=THEME["fg"],
        )

    def _build_layout(self) -> None:
        container = ttk.Frame(self.root, padding=10)
        container.pack(fill=tk.BOTH, expand=True)

        panels = ttk.Frame(container)
        panels.grid(row=0, column=0, rowspan=2, sticky="nsew")

        scan_frame = ttk.Frame(panels, style="Panel.TFrame", padding=(0, 0, 6, 0))
        scan_frame.grid(row=0, column=0, sticky="nsew")
        ttk.Label(scan_frame, text="Pełny skan", style="Heading.TLabel").pack(anchor="w", pady=(0, 4))

        scan_canvas_frame = ttk.Frame(scan_frame)
        scan_canvas_frame.pack(fill=tk.BOTH, expand=True)

        scan_w = int(self.image.shape[1] * self.base_scale)
        scan_h = int(self.image.shape[0] * self.base_scale)
        self.scan_canvas = tk.Canvas(
            scan_canvas_frame,
            width=scan_w,
            height=scan_h,
            highlightthickness=0,
            cursor="hand2",
            bg=THEME["bg"],
            bd=0,
        )
        scan_h_scroll = ttk.Scrollbar(scan_canvas_frame, orient=tk.HORIZONTAL, command=self.scan_canvas.xview)
        scan_v_scroll = ttk.Scrollbar(scan_canvas_frame, orient=tk.VERTICAL, command=self.scan_canvas.yview)
        self.scan_canvas.configure(xscrollcommand=scan_h_scroll.set, yscrollcommand=scan_v_scroll.set)
        self.scan_canvas.grid(row=0, column=0, sticky="nsew")
        scan_v_scroll.grid(row=0, column=1, sticky="ns")
        scan_h_scroll.grid(row=1, column=0, sticky="ew")
        scan_canvas_frame.columnconfigure(0, weight=1)
        scan_canvas_frame.rowconfigure(0, weight=1)

        self.scan_canvas.bind("<Button-1>", self._on_scan_mouse_down)
        self.scan_canvas.bind("<B1-Motion>", self._on_scan_mouse_drag)
        self.scan_canvas.bind("<ButtonRelease-1>", self._on_scan_mouse_up)
        self.scan_canvas.bind("<MouseWheel>", self._on_scan_mouse_wheel)
        self.scan_canvas.bind("<Button-4>", lambda event: self._on_scan_mouse_wheel_scroll(event, 1))
        self.scan_canvas.bind("<Button-5>", lambda event: self._on_scan_mouse_wheel_scroll(event, -1))
        self.scan_canvas.focus_set()

        preview_frame = ttk.Frame(panels, style="Panel.TFrame", padding=(6, 0, 6, 0))
        preview_frame.grid(row=0, column=1, sticky="nsew")
        ttk.Label(preview_frame, text="Podgląd wycięcia", style="Heading.TLabel").pack(anchor="w", pady=(0, 4))

        preview_canvas_frame = ttk.Frame(preview_frame)
        preview_canvas_frame.pack(fill=tk.BOTH, expand=True)

        self.preview_canvas = tk.Canvas(
            preview_canvas_frame,
            width=scan_w,
            height=scan_h,
            highlightthickness=0,
            cursor="arrow",
            bg=THEME["bg"],
            bd=0,
        )
        preview_h_scroll = ttk.Scrollbar(preview_canvas_frame, orient=tk.HORIZONTAL, command=self.preview_canvas.xview)
        preview_v_scroll = ttk.Scrollbar(preview_canvas_frame, orient=tk.VERTICAL, command=self.preview_canvas.yview)
        self.preview_canvas.configure(xscrollcommand=preview_h_scroll.set, yscrollcommand=preview_v_scroll.set)
        self.preview_canvas.grid(row=0, column=0, sticky="nsew")
        preview_v_scroll.grid(row=0, column=1, sticky="ns")
        preview_h_scroll.grid(row=1, column=0, sticky="ew")
        preview_canvas_frame.columnconfigure(0, weight=1)
        preview_canvas_frame.rowconfigure(0, weight=1)

        self.preview_canvas.bind("<MouseWheel>", self._on_preview_mouse_wheel)
        self.preview_canvas.bind("<Button-4>", lambda event: self._on_preview_mouse_wheel_scroll(event, 1))
        self.preview_canvas.bind("<Button-5>", lambda event: self._on_preview_mouse_wheel_scroll(event, -1))

        panels.columnconfigure(0, weight=1)
        panels.columnconfigure(1, weight=1)
        panels.rowconfigure(0, weight=1)

        controls = ttk.Frame(container, style="Panel.TFrame", padding=12)
        controls.grid(row=0, column=1, sticky="ns")

        ttk.Label(controls, text="Wybór zdjęcia", style="Heading.TLabel").pack(anchor="w", pady=(0, 4))

        nav_frame = ttk.Frame(controls, style="Panel.TFrame")
        nav_frame.pack(fill=tk.X, pady=(0, 12))
        ttk.Button(nav_frame, text="< Poprzednie", width=11, command=self._prev_photo).pack(side=tk.LEFT, padx=(0, 2))
        ttk.Button(nav_frame, text="Następne >", width=11, command=self._next_photo).pack(side=tk.RIGHT, padx=(2, 0))

        self.selection_var = tk.StringVar()
        ttk.Label(
            controls,
            textvariable=self.selection_var,
            style="Panel.TLabel",
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w", pady=(0, 8))

        ttk.Label(controls, text="Szerokość obszaru", style="Panel.TLabel").pack(anchor="w", pady=(2, 2))
        ttk.Button(controls, text="Increase height", width=24, command=lambda: self._resize_selected(20, 0)).pack(
            fill=tk.X, pady=(2, 2)
        )
        ttk.Button(controls, text="Decrease height", width=24, command=lambda: self._resize_selected(-20, 0)).pack(
            fill=tk.X, pady=2
        )

        ttk.Label(controls, text="Wysokość obszaru", style="Panel.TLabel").pack(anchor="w", pady=(2, 2))
        ttk.Button(controls, text="Increase width", width=24, command=lambda: self._resize_selected(0, 20)).pack(
            fill=tk.X, pady=2
        )
        ttk.Button(controls, text="Decrease width", width=24, command=lambda: self._resize_selected(0, -20)).pack(
            fill=tk.X, pady=2
        )

        ttk.Label(controls, text="Margines wycinania", style="Panel.TLabel").pack(anchor="w", pady=(12, 2))
        ttk.Label(controls, text="Margines X", style="Panel.TLabel").pack(anchor="w")
        self.margin_x_scale = ttk.Scale(
            controls,
            from_=0,
            to=150,
            orient=tk.HORIZONTAL,
            variable=self.margin_x_var,
            command=self._on_margin_x_change,
        )
        self.margin_x_scale.pack(fill=tk.X, pady=(0, 6))
        self.margin_x_scale.bind("<ButtonRelease-1>", lambda _event: self._flush_margin_render())

        ttk.Label(controls, text="Margines Y", style="Panel.TLabel").pack(anchor="w")
        self.margin_y_scale = ttk.Scale(
            controls,
            from_=0,
            to=150,
            orient=tk.HORIZONTAL,
            variable=self.margin_y_var,
            command=self._on_margin_y_change,
        )
        self.margin_y_scale.pack(fill=tk.X, pady=(0, 2))
        self.margin_y_scale.bind("<ButtonRelease-1>", lambda _event: self._flush_margin_render())

        ttk.Label(controls, text="Obrót", style="Panel.TLabel").pack(anchor="w", pady=(12, 2))
        ttk.Button(controls, text="Obróć w lewo", width=24, command=lambda: self._rotate_selected(-1.5)).pack(
            fill=tk.X, pady=2
        )
        ttk.Button(controls, text="Obróć w prawo", width=24, command=lambda: self._rotate_selected(1.5)).pack(
            fill=tk.X, pady=2
        )

        ttk.Button(controls, text="Dopasuj skan (Zoom)", width=24, command=self._reset_scan_zoom).pack(
            fill=tk.X, pady=(12, 2)
        )
        ttk.Button(controls, text="Dopasuj podgląd (Zoom)", width=24, command=self._reset_preview_zoom).pack(
            fill=tk.X, pady=2
        )
        ttk.Button(controls, text="Resetuj obszary", width=24, command=self._reset_regions).pack(
            fill=tk.X, pady=(2, 2)
        )

        footer = ttk.Frame(controls, style="Panel.TFrame")
        footer.pack(fill=tk.X, pady=(18, 0), side=tk.BOTTOM)
        ttk.Button(footer, text="Zastosuj", width=24, command=self._apply).pack(fill=tk.X, pady=2)
        ttk.Button(footer, text="Zastosuj do wszystkich (Auto)", width=24, command=self._apply_auto_all).pack(
            fill=tk.X, pady=2
        )
        ttk.Button(footer, text="Anuluj", width=24, command=self._cancel).pack(fill=tk.X, pady=2)

        status = ttk.Label(container, textvariable=self.status_var, style="Status.TLabel", anchor="w")
        status.grid(row=1, column=1, sticky="sew", padx=(12, 0), pady=(12, 0))

        container.columnconfigure(0, weight=1)
        container.rowconfigure(0, weight=1)

    def _invalidate_cache(self, index: int | None = None) -> None:
        if index is None:
            self._extracted_np_cache.clear()
        else:
            self._extracted_np_cache.pop(index, None)
        self._preview_cache_key = None

    def _invalidate_background_cache(self) -> None:
        self._scan_bg_cache_key = None

    def _scan_scale(self) -> float:
        return self.base_scale * self.state.scan_zoom

    def _display_image(self) -> np.ndarray:
        scale = self._scan_scale()
        return cv2.resize(
            self.image,
            (max(1, int(self.image.shape[1] * scale)), max(1, int(self.image.shape[0] * scale))),
            interpolation=cv2.INTER_AREA if scale <= 1.0 else cv2.INTER_LINEAR,
        )

    def _display_quad(self, quad: np.ndarray) -> np.ndarray:
        return quad * self._scan_scale()

    def _sync_controls_from_selection(self) -> None:
        region = self.state.regions[self.state.selected_index]
        self._syncing_controls = True
        self.margin_x_var.set(int(region.crop_margin_x or 0))
        self.margin_y_var.set(int(region.crop_margin_y or 0))
        self._syncing_controls = False

    def _render(
        self,
        *,
        scan_image: bool = True,
        scan_overlays: bool = True,
        preview_image: bool = True,
        preview_overlays: bool = True,
    ) -> None:
        if scan_image:
            self._render_scan_background()
        if scan_overlays:
            self._draw_scan_overlays()
        if preview_image:
            self._render_preview_image()
        if preview_overlays:
            self._draw_preview_overlays()
        self._update_status_labels()

    def _update_status_labels(self) -> None:
        selected = self.state.selected_index + 1
        total = len(self.state.regions)
        region = self.state.regions[self.state.selected_index]
        self.selection_var.set(f"Zdjęcie: {selected} z {total}")

        info = (
            f"Margines X/Y: {region.crop_margin_x}px / {region.crop_margin_y}px. "
            f"Zoom skanu: {int(self.state.scan_zoom * 100)}%, "
            f"zoom podglądu: {int(self.state.preview_zoom * 100)}%."
        )
        self.status_var.set(info)

    def _render_scan_background(self) -> None:
        cache_key = ("scan", round(self.state.scan_zoom, 6))
        if self._scan_bg_cache_key == cache_key and self.scan_photo is not None:
            return

        self.scan_photo = _photo_image_from_bgr(self._display_image())
        self._scan_bg_cache_key = cache_key

        self.scan_canvas.delete("background")
        self.scan_canvas.create_image(0, 0, image=self.scan_photo, anchor=tk.NW, tags="background")
        self.scan_canvas.tag_lower("background")
        self.scan_canvas.config(scrollregion=(0, 0, self.scan_photo.width(), self.scan_photo.height()))

    def _draw_scan_overlays(self) -> None:
        self.scan_canvas.delete("overlay")

        for index, region in enumerate(self.state.regions):
            display_quad = self._display_quad(region.corners)
            points = [coord for point in display_quad for coord in point.tolist()]
            is_selected = index == self.state.selected_index
            color = THEME["selected_quad"] if is_selected else THEME["unselected_quad"]
            width = 3 if is_selected else 2
            self.scan_canvas.create_polygon(points, outline=color, width=width, fill="", smooth=False, tags="overlay")

            outer_quad = _expand_quad_margins(
                region.corners,
                float(region.crop_margin_x or 0),
                float(region.crop_margin_y or 0),
            )
            outer_points = [coord for point in self._display_quad(outer_quad) for coord in point.tolist()]
            self.scan_canvas.create_polygon(
                outer_points,
                outline=THEME["margin_selected"] if is_selected else THEME["margin_unselected"],
                width=2,
                dash=(6, 4),
                fill="",
                smooth=False,
                tags="overlay",
            )

            center = display_quad.mean(axis=0)
            self.scan_canvas.create_text(
                center[0],
                center[1],
                text=str(index + 1),
                fill=THEME["text_index"],
                font=("Segoe UI", 16, "bold"),
                tags="overlay",
            )

    def _preview_geometry_key(self) -> tuple:
        region = self.state.regions[self.state.selected_index]
        return (
            self.state.selected_index,
            region.corners.tobytes(),
            int(region.crop_margin_x or 0),
            int(region.crop_margin_y or 0),
        )

    def _get_extracted_image(self, idx: int) -> np.ndarray:
        if idx not in self._extracted_np_cache:
            region = self.state.regions[idx]
            self._extracted_np_cache[idx] = rectify_photo(
                self.image,
                region.corners,
                margin=0,
                crop_margin=(int(region.crop_margin_x or 0), int(region.crop_margin_y or 0)),
            )
        return self._extracted_np_cache[idx]

    def _preview_viewport(self) -> tuple[int, int]:
        self.root.update_idletasks()
        fallback_w = int(self.image.shape[1] * self.base_scale)
        fallback_h = int(self.image.shape[0] * self.base_scale)
        vp_w = max(self.preview_canvas.winfo_width(), fallback_w, 1)
        vp_h = max(self.preview_canvas.winfo_height(), fallback_h, 1)
        return vp_w, vp_h

    def _center_preview_scroll(self) -> None:
        self.preview_canvas.xview_moveto(0.0)
        self.preview_canvas.yview_moveto(0.0)

    def _render_preview_image(self) -> None:
        if not self.state.regions:
            return

        cache_key = ("preview", round(self.state.preview_zoom, 6), self._preview_geometry_key())
        if self._preview_cache_key == cache_key and self.preview_photo is not None:
            return

        idx = self.state.selected_index
        img_np = self._get_extracted_image(idx)

        vp_w, vp_h = self._preview_viewport()
        self.preview_canvas.config(scrollregion=(0, 0, vp_w, vp_h))

        height, width = img_np.shape[:2]
        padding = 60
        fit_scale = min((vp_w - padding) / max(1, width), (vp_h - padding) / max(1, height))
        scale = fit_scale * self.state.preview_zoom

        new_w = max(1, int(width * scale))
        new_h = max(1, int(height * scale))

        resized = cv2.resize(
            img_np,
            (new_w, new_h),
            interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR,
        )

        self.preview_photo = _photo_image_from_bgr(resized)
        self._preview_cache_key = cache_key
        self._preview_display_size = (new_w, new_h, vp_w, vp_h)

        self.preview_canvas.delete("background")
        center_x, center_y = vp_w / 2, vp_h / 2
        self.preview_canvas.create_image(center_x, center_y, image=self.preview_photo, anchor=tk.CENTER, tags="background")
        self.preview_canvas.tag_lower("background")
        self._center_preview_scroll()

    def _draw_preview_overlays(self) -> None:
        self.preview_canvas.delete("overlay")
        if not self.state.regions or self.preview_photo is None:
            return

        new_w, new_h, canvas_w, canvas_h = self._preview_display_size
        center_x, center_y = canvas_w / 2, canvas_h / 2
        self.preview_canvas.create_rectangle(
            center_x - new_w / 2,
            center_y - new_h / 2,
            center_x + new_w / 2,
            center_y + new_h / 2,
            outline=THEME["margin_selected"],
            width=2,
            dash=(6, 4),
            tags="overlay",
        )

    def _scan_image_point_from_event(self, event) -> np.ndarray:
        canvas_x = self.scan_canvas.canvasx(event.x)
        canvas_y = self.scan_canvas.canvasy(event.y)
        return np.array([canvas_x, canvas_y], dtype=np.float32) / self._scan_scale()

    def _select_closest(self, point: np.ndarray) -> int | None:
        distances = [_quad_hit_distance(point, region.corners) for region in self.state.regions]
        best_index = int(np.argmin(distances))
        if distances[best_index] <= max(25.0 / self._scan_scale(), 40.0):
            return best_index
        return None

    def _on_scan_mouse_down(self, event) -> None:
        point = self._scan_image_point_from_event(event)
        selected = self._select_closest(point)
        if selected is not None:
            selection_changed = selected != self.state.selected_index
            self.state.selected_index = selected
            self._sync_controls_from_selection()
            self._drag_mode = "move_region"
            self._drag_start_image = point
            if selection_changed:
                self._render(
                    scan_image=False,
                    scan_overlays=True,
                    preview_image=True,
                    preview_overlays=True,
                )
            else:
                self._render(scan_image=False, scan_overlays=True)
            return

        self._drag_mode = "pan"
        self.scan_canvas.scan_mark(event.x, event.y)

    def _on_scan_mouse_drag(self, event) -> None:
        if self._drag_mode == "pan":
            self.scan_canvas.scan_dragto(event.x, event.y, gain=1)
            return

        if self._drag_mode != "move_region" or self._drag_start_image is None:
            return

        current = self._scan_image_point_from_event(event)
        delta = current - self._drag_start_image
        region = self.state.regions[self.state.selected_index]
        region.corners = _translate_quad(region.corners, delta)
        self._drag_start_image = current
        self._invalidate_cache(self.state.selected_index)
        self._render(scan_image=False, scan_overlays=True)

    def _on_scan_mouse_up(self, _event) -> None:
        if self._drag_mode == "move_region":
            self._render(preview_image=True, preview_overlays=True)
        self._drag_mode = None
        self._drag_start_image = None

    def _set_scan_zoom(self, new_zoom: float, focus_event=None) -> None:
        old_zoom = self.state.scan_zoom
        new_zoom = max(0.5, min(2.5, new_zoom))
        if abs(new_zoom - old_zoom) < 1e-6:
            return

        if focus_event is not None:
            canvas_x = self.scan_canvas.canvasx(focus_event.x)
            canvas_y = self.scan_canvas.canvasy(focus_event.y)
            image_x = canvas_x / (self.base_scale * old_zoom)
            image_y = canvas_y / (self.base_scale * old_zoom)
        else:
            image_x = None
            image_y = None

        self.state.scan_zoom = new_zoom
        self._invalidate_background_cache()
        self._render(scan_image=True, scan_overlays=True)

        if image_x is not None and image_y is not None and focus_event is not None:
            new_canvas_x = image_x * self.base_scale * new_zoom
            new_canvas_y = image_y * self.base_scale * new_zoom
            cw = max(self.scan_canvas.winfo_width(), 1)
            ch = max(self.scan_canvas.winfo_height(), 1)
            self.scan_canvas.xview_moveto(max(0.0, (new_canvas_x - focus_event.x) / cw))
            self.scan_canvas.yview_moveto(max(0.0, (new_canvas_y - focus_event.y) / ch))

    def _set_preview_zoom(self, new_zoom: float, focus_event=None) -> None:
        old_zoom = self.state.preview_zoom
        new_zoom = max(0.5, min(2.5, new_zoom))
        if abs(new_zoom - old_zoom) < 1e-6:
            return

        if focus_event is not None:
            canvas_x = self.preview_canvas.canvasx(focus_event.x)
            canvas_y = self.preview_canvas.canvasy(focus_event.y)
            vp_w, vp_h = self._preview_viewport()
            image_x = (canvas_x - vp_w / 2) / old_zoom + vp_w / 2
            image_y = (canvas_y - vp_h / 2) / old_zoom + vp_h / 2
        else:
            image_x = None
            image_y = None

        self.state.preview_zoom = new_zoom
        self._preview_cache_key = None
        self._render(preview_image=True, preview_overlays=True)

        if image_x is not None and image_y is not None and focus_event is not None:
            vp_w, vp_h = self._preview_viewport()
            new_canvas_x = (image_x - vp_w / 2) * new_zoom + vp_w / 2
            new_canvas_y = (image_y - vp_h / 2) * new_zoom + vp_h / 2
            cw = max(self.preview_canvas.winfo_width(), 1)
            ch = max(self.preview_canvas.winfo_height(), 1)
            self.preview_canvas.xview_moveto(max(0.0, (new_canvas_x - focus_event.x) / cw))
            self.preview_canvas.yview_moveto(max(0.0, (new_canvas_y - focus_event.y) / ch))

    def _on_scan_mouse_wheel(self, event) -> None:
        step = 1.1 if event.delta > 0 else 1.0 / 1.1
        self._set_scan_zoom(self.state.scan_zoom * step, focus_event=event)

    def _on_scan_mouse_wheel_scroll(self, event, direction: int) -> None:
        step = 1.1 if direction > 0 else 1.0 / 1.1
        self._set_scan_zoom(self.state.scan_zoom * step, focus_event=event)

    def _on_preview_mouse_wheel(self, event) -> None:
        step = 1.1 if event.delta > 0 else 1.0 / 1.1
        self._set_preview_zoom(self.state.preview_zoom * step, focus_event=event)

    def _on_preview_mouse_wheel_scroll(self, event, direction: int) -> None:
        step = 1.1 if direction > 0 else 1.0 / 1.1
        self._set_preview_zoom(self.state.preview_zoom * step, focus_event=event)

    def _reset_regions(self) -> None:
        self.state.regions = _clone_regions(self._initial_regions)
        self._sync_controls_from_selection()
        self._invalidate_cache()
        self._invalidate_background_cache()
        self._render(scan_image=True, scan_overlays=True, preview_image=True, preview_overlays=True)

    def _rotate_selected(self, angle_degrees: float) -> None:
        region = self.state.regions[self.state.selected_index]
        region.corners = _rotate_quad(region.corners, angle_degrees)
        self._invalidate_cache(self.state.selected_index)
        self._render(scan_image=False, scan_overlays=True, preview_image=True, preview_overlays=True)

    def _resize_selected(self, delta_width: float, delta_height: float) -> None:
        region = self.state.regions[self.state.selected_index]
        region.corners = _resize_quad(region.corners, delta_width=delta_width, delta_height=delta_height)
        self._invalidate_cache(self.state.selected_index)
        self._render(scan_image=False, scan_overlays=True, preview_image=True, preview_overlays=True)

    def _apply_margin_change(self, axis: str, value: str) -> None:
        if self._syncing_controls:
            return

        region = self.state.regions[self.state.selected_index]
        margin_value = int(float(value))
        if axis == "x":
            region.crop_margin_x = margin_value
        else:
            region.crop_margin_y = margin_value

        self._invalidate_cache(self.state.selected_index)
        self._update_status_labels()
        self._render(scan_image=False, scan_overlays=True, preview_overlays=True)
        self._schedule_margin_render()

    def _on_margin_x_change(self, value: str) -> None:
        self._apply_margin_change("x", value)

    def _on_margin_y_change(self, value: str) -> None:
        self._apply_margin_change("y", value)

    def _schedule_margin_render(self) -> None:
        if self._margin_debounce_id is not None:
            self.root.after_cancel(self._margin_debounce_id)
        self._margin_debounce_id = self.root.after(MARGIN_DEBOUNCE_MS, self._debounced_margin_render)

    def _flush_margin_render(self) -> None:
        if self._margin_debounce_id is not None:
            self.root.after_cancel(self._margin_debounce_id)
            self._margin_debounce_id = None
        self._render(preview_image=True, preview_overlays=True)

    def _debounced_margin_render(self) -> None:
        self._margin_debounce_id = None
        self._render(preview_image=True, preview_overlays=True)

    def _next_photo(self) -> None:
        if self.state.selected_index < len(self.state.regions) - 1:
            self.state.selected_index += 1
            self._sync_controls_from_selection()
            self._reset_preview_zoom()
            self._render(scan_image=False, scan_overlays=True, preview_image=True, preview_overlays=True)

    def _prev_photo(self) -> None:
        if self.state.selected_index > 0:
            self.state.selected_index -= 1
            self._sync_controls_from_selection()
            self._reset_preview_zoom()
            self._render(scan_image=False, scan_overlays=True, preview_image=True, preview_overlays=True)

    def _reset_scan_zoom(self) -> None:
        self._set_scan_zoom(1.0)
        self.scan_canvas.xview_moveto(0.0)
        self.scan_canvas.yview_moveto(0.0)

    def _reset_preview_zoom(self) -> None:
        self._set_preview_zoom(1.0)
        self.preview_canvas.xview_moveto(0.0)
        self.preview_canvas.yview_moveto(0.0)

    def _build_result(self) -> list[PhotoRegion]:
        return [
            PhotoRegion(
                corners=order_corners(region.corners).astype(np.float32),
                crop_margin_x=int(region.crop_margin_x or 0),
                crop_margin_y=int(region.crop_margin_y or 0),
            )
            for region in self.state.regions
        ]

    def _apply(self) -> None:
        self.result = ReviewResult(regions=self._build_result(), auto_all_remaining=False)
        self.root.destroy()

    def _apply_auto_all(self) -> None:
        self.result = ReviewResult(regions=self._build_result(), auto_all_remaining=True)
        self.root.destroy()

    def _cancel(self) -> None:
        self.result = ReviewResult(regions=None, auto_all_remaining=False)
        self.root.destroy()

    def run(self) -> ReviewResult:
        self.root.mainloop()
        return self.result or ReviewResult(regions=None, auto_all_remaining=False)


def review_detected_regions(
    image: np.ndarray,
    regions: list[PhotoRegion],
    title: str,
) -> ReviewResult:
    default_crop_margin = 0
    if regions:
        region = regions[0]
        default_crop_margin = 0 if region.crop_margin_x is None else int(region.crop_margin_x)
    editor = ScanReviewEditor(image, regions, title, default_crop_margin)
    return editor.run()
