from __future__ import annotations

import tkinter as tk
from dataclasses import dataclass

import cv2
import numpy as np

from extractor import PhotoRegion
from geometry import order_corners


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
    if width < height:
        width, height = height, width
        angle += 90.0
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
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    success, encoded = cv2.imencode(".ppm", rgb)
    if not success:
        raise RuntimeError("Nie udało się przygotować obrazu do podglądu.")
    return tk.PhotoImage(data=encoded.tobytes())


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
    zoom: float = 1.0


class ScanReviewEditor:
    def __init__(self, image: np.ndarray, regions: list[PhotoRegion], title: str, default_crop_margin: int):
        if not regions:
            raise ValueError("Edytor wymaga co najmniej jednego obszaru.")

        self.image = image
        self.title = title
        self.base_scale = _fit_scale(image.shape[1], image.shape[0])
        self.photo = None
        self.root = tk.Tk()
        self.root.title(f"Korekta obszarow: {title}")
        self.root.protocol("WM_DELETE_WINDOW", self._cancel)

        normalized_regions: list[PhotoRegion] = []
        for region in regions:
            normalized_regions.append(
                PhotoRegion(
                    corners=order_corners(region.corners).astype(np.float32),
                    crop_margin_x=default_crop_margin if region.crop_margin_x is None else int(region.crop_margin_x),
                    crop_margin_y=default_crop_margin if region.crop_margin_y is None else int(region.crop_margin_y),
                )
            )

        self.state = _EditorState(regions=normalized_regions, zoom=1.0)
        self._initial_regions = _clone_regions(normalized_regions)
        self.result: ReviewResult | None = None
        self.status_var = tk.StringVar()
        self.zoom_var = tk.DoubleVar(value=100.0)
        self.margin_x_var = tk.IntVar(value=default_crop_margin)
        self.margin_y_var = tk.IntVar(value=default_crop_margin)
        self._drag_mode: str | None = None
        self._drag_start_image: np.ndarray | None = None

        self._build_layout()
        self._sync_controls_from_selection()
        self._render()

    def _build_layout(self) -> None:
        container = tk.Frame(self.root, padx=10, pady=10)
        container.pack(fill=tk.BOTH, expand=True)

        canvas_frame = tk.Frame(container)
        canvas_frame.grid(row=0, column=0, rowspan=2, sticky="nsew")

        self.canvas = tk.Canvas(
            canvas_frame,
            width=int(self.image.shape[1] * self.base_scale),
            height=int(self.image.shape[0] * self.base_scale),
            highlightthickness=0,
            cursor="hand2",
        )
        h_scroll = tk.Scrollbar(canvas_frame, orient=tk.HORIZONTAL, command=self.canvas.xview)
        v_scroll = tk.Scrollbar(canvas_frame, orient=tk.VERTICAL, command=self.canvas.yview)
        self.canvas.configure(xscrollcommand=h_scroll.set, yscrollcommand=v_scroll.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        v_scroll.grid(row=0, column=1, sticky="ns")
        h_scroll.grid(row=1, column=0, sticky="ew")
        canvas_frame.columnconfigure(0, weight=1)
        canvas_frame.rowconfigure(0, weight=1)
        self.canvas.bind("<Button-1>", self._on_mouse_down)
        self.canvas.bind("<B1-Motion>", self._on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_mouse_up)
        self.canvas.bind("<MouseWheel>", self._on_mouse_wheel)
        self.canvas.bind("<Button-4>", lambda event: self._on_mouse_wheel_scroll(event, 1))
        self.canvas.bind("<Button-5>", lambda event: self._on_mouse_wheel_scroll(event, -1))
        self.canvas.focus_set()

        controls = tk.Frame(container, padx=12)
        controls.grid(row=0, column=1, sticky="ns")

        tk.Label(controls, text="Edycja zaznaczonego obszaru", font=("Segoe UI", 11, "bold")).pack(
            anchor="w", pady=(0, 8)
        )
        tk.Label(
            controls,
            text=(
                "Kliknij obszar, aby go zaznaczyc.\n"
                "Przeciagaj zaznaczony obszar, aby go przesunac.\n"
                "Scroll: zoom, przeciagnij tlo: przesun widok."
            ),
            justify=tk.LEFT,
        ).pack(anchor="w", pady=(0, 12))

        self.selection_var = tk.StringVar()
        tk.Label(controls, textvariable=self.selection_var).pack(anchor="w", pady=(0, 10))

        tk.Button(controls, text="Dopasuj widok", width=18, command=self._reset_zoom).pack(fill=tk.X, pady=(0, 12))

        tk.Label(controls, text="Rozmiar obszaru").pack(anchor="w", pady=(2, 2))
        tk.Button(controls, text="Szerzej", width=18, command=lambda: self._resize_selected(20, 0)).pack(
            fill=tk.X, pady=(2, 2)
        )
        tk.Button(controls, text="Węziej", width=18, command=lambda: self._resize_selected(-20, 0)).pack(
            fill=tk.X, pady=2
        )
        tk.Button(controls, text="Wyzej", width=18, command=lambda: self._resize_selected(0, 20)).pack(
            fill=tk.X, pady=2
        )
        tk.Button(controls, text="Nizej", width=18, command=lambda: self._resize_selected(0, -20)).pack(
            fill=tk.X, pady=2
        )

        tk.Label(controls, text="Margines wycinania").pack(anchor="w", pady=(12, 2))
        tk.Label(controls, text="Margines X").pack(anchor="w")
        self.margin_x_scale = tk.Scale(
            controls,
            from_=0,
            to=150,
            orient=tk.HORIZONTAL,
            variable=self.margin_x_var,
            command=self._on_margin_x_change,
        )
        self.margin_x_scale.pack(fill=tk.X, pady=(0, 6))
        tk.Label(controls, text="Margines Y").pack(anchor="w")
        self.margin_y_scale = tk.Scale(
            controls,
            from_=0,
            to=150,
            orient=tk.HORIZONTAL,
            variable=self.margin_y_var,
            command=self._on_margin_y_change,
        )
        self.margin_y_scale.pack(fill=tk.X, pady=(0, 2))

        tk.Label(controls, text="Obrot").pack(anchor="w", pady=(12, 2))
        tk.Button(controls, text="Obroc w lewo", width=18, command=lambda: self._rotate_selected(-3.0)).pack(
            fill=tk.X, pady=2
        )
        tk.Button(controls, text="Obroc w prawo", width=18, command=lambda: self._rotate_selected(3.0)).pack(
            fill=tk.X, pady=2
        )
        tk.Button(controls, text="Resetuj obszary", width=18, command=self._reset_regions).pack(
            fill=tk.X, pady=(12, 2)
        )

        footer = tk.Frame(controls)
        footer.pack(fill=tk.X, pady=(18, 0))
        tk.Button(footer, text="Zastosuj", width=18, command=self._apply).pack(fill=tk.X, pady=2)
        tk.Button(
            footer,
            text="Automatycznie przytnij wszystkie",
            width=18,
            command=self._apply_auto_all,
        ).pack(fill=tk.X, pady=2)
        tk.Button(footer, text="Anuluj", width=18, command=self._cancel).pack(fill=tk.X, pady=2)

        status = tk.Label(container, textvariable=self.status_var, anchor="w")
        status.grid(row=1, column=1, sticky="sew", padx=(12, 0), pady=(12, 0))

        container.columnconfigure(0, weight=1)
        container.rowconfigure(0, weight=1)

    def _current_scale(self) -> float:
        return self.base_scale * self.state.zoom

    def _display_image(self) -> np.ndarray:
        scale = self._current_scale()
        return cv2.resize(
            self.image,
            (max(1, int(self.image.shape[1] * scale)), max(1, int(self.image.shape[0] * scale))),
            interpolation=cv2.INTER_AREA if scale <= 1.0 else cv2.INTER_LINEAR,
        )

    def _display_quad(self, quad: np.ndarray) -> np.ndarray:
        return quad * self._current_scale()

    def _sync_controls_from_selection(self) -> None:
        region = self.state.regions[self.state.selected_index]
        self.margin_x_var.set(int(region.crop_margin_x or 0))
        self.margin_y_var.set(int(region.crop_margin_y or 0))

    def _render_base_image(self) -> np.ndarray:
        rendered = self._display_image()
        selected_region = self.state.regions[self.state.selected_index]
        outer_quad = _expand_quad_margins(
            selected_region.corners,
            float(selected_region.crop_margin_x or 0),
            float(selected_region.crop_margin_y or 0),
        )

        inner = np.round(self._display_quad(selected_region.corners)).astype(np.int32)
        outer = np.round(self._display_quad(outer_quad)).astype(np.int32)
        overlay = rendered.copy()
        ring_mask = np.zeros(rendered.shape[:2], dtype=np.uint8)
        cv2.fillConvexPoly(ring_mask, outer, 255)
        cv2.fillConvexPoly(ring_mask, inner, 0)
        overlay[ring_mask > 0] = (0, 220, 255)
        rendered = cv2.addWeighted(overlay, 0.5, rendered, 0.5, 0.0)
        return rendered

    def _render(self) -> None:
        self.photo = _photo_image_from_bgr(self._render_base_image())
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.photo, anchor=tk.NW)
        self.canvas.config(scrollregion=(0, 0, self.photo.width(), self.photo.height()))

        for index, region in enumerate(self.state.regions):
            display_quad = self._display_quad(region.corners)
            points = [coord for point in display_quad for coord in point.tolist()]
            color = "#00ff66" if index == self.state.selected_index else "#ffaa00"
            width = 3 if index == self.state.selected_index else 2
            self.canvas.create_polygon(points, outline=color, width=width, fill="", smooth=False)

            outer_quad = _expand_quad_margins(
                region.corners,
                float(region.crop_margin_x or 0),
                float(region.crop_margin_y or 0),
            )
            outer_points = [coord for point in self._display_quad(outer_quad) for coord in point.tolist()]
            self.canvas.create_polygon(
                outer_points,
                outline="#00bfff" if index == self.state.selected_index else "#6688aa",
                width=2,
                dash=(6, 4),
                fill="",
                smooth=False,
            )

            center = display_quad.mean(axis=0)
            self.canvas.create_text(
                center[0],
                center[1],
                text=str(index + 1),
                fill="#ff3333",
                font=("Segoe UI", 16, "bold"),
            )

        selected = self.state.selected_index + 1
        total = len(self.state.regions)
        region = self.state.regions[self.state.selected_index]
        self.selection_var.set(f"Zaznaczony obszar: {selected}/{total}")
        self.status_var.set(
            f"Margines X/Y: {region.crop_margin_x}px / {region.crop_margin_y}px. "
            f"Zoom: {int(self.state.zoom * 100)}%. "
            "Niebieski obszar pokazuje dodatkowy zapas wycinania."
        )

    def _image_point_from_event(self, event) -> np.ndarray:
        canvas_x = self.canvas.canvasx(event.x)
        canvas_y = self.canvas.canvasy(event.y)
        return np.array([canvas_x, canvas_y], dtype=np.float32) / self._current_scale()

    def _select_closest(self, point: np.ndarray) -> int | None:
        distances = [_quad_hit_distance(point, region.corners) for region in self.state.regions]
        best_index = int(np.argmin(distances))
        if distances[best_index] <= max(25.0 / self._current_scale(), 40.0):
            return best_index
        return None

    def _on_mouse_down(self, event) -> None:
        point = self._image_point_from_event(event)
        selected = self._select_closest(point)
        if selected is not None:
            self.state.selected_index = selected
            self._sync_controls_from_selection()
            self._drag_mode = "move_region"
            self._drag_start_image = point
            self._render()
            return

        self._drag_mode = "pan"
        self.canvas.scan_mark(event.x, event.y)

    def _on_mouse_drag(self, event) -> None:
        if self._drag_mode == "pan":
            self.canvas.scan_dragto(event.x, event.y, gain=1)
            return

        if self._drag_mode != "move_region" or self._drag_start_image is None:
            return

        current = self._image_point_from_event(event)
        delta = current - self._drag_start_image
        region = self.state.regions[self.state.selected_index]
        region.corners = _translate_quad(region.corners, delta)
        self._drag_start_image = current
        self._render()

    def _on_mouse_up(self, _event) -> None:
        self._drag_mode = None
        self._drag_start_image = None

    def _set_zoom(self, new_zoom: float, focus_event=None) -> None:
        old_zoom = self.state.zoom
        new_zoom = max(0.5, min(2.5, new_zoom))
        if abs(new_zoom - old_zoom) < 1e-6:
            return

        if focus_event is not None:
            canvas_x = self.canvas.canvasx(focus_event.x)
            canvas_y = self.canvas.canvasy(focus_event.y)
            image_x = canvas_x / (self.base_scale * old_zoom)
            image_y = canvas_y / (self.base_scale * old_zoom)
        else:
            image_x = None
            image_y = None

        self.state.zoom = new_zoom
        self.zoom_var.set(new_zoom * 100.0)
        self._render()

        if image_x is not None and image_y is not None:
            new_canvas_x = image_x * self.base_scale * new_zoom
            new_canvas_y = image_y * self.base_scale * new_zoom
            self.canvas.xview_moveto(max(0.0, (new_canvas_x - focus_event.x) / max(self.photo.width(), 1)))
            self.canvas.yview_moveto(max(0.0, (new_canvas_y - focus_event.y) / max(self.photo.height(), 1)))

    def _on_mouse_wheel(self, event) -> None:
        step = 1.1 if event.delta > 0 else 1.0 / 1.1
        self._set_zoom(self.state.zoom * step, focus_event=event)

    def _on_mouse_wheel_scroll(self, event, direction: int) -> None:
        step = 1.1 if direction > 0 else 1.0 / 1.1
        self._set_zoom(self.state.zoom * step, focus_event=event)

    def _reset_regions(self) -> None:
        self.state.regions = _clone_regions(self._initial_regions)
        self._sync_controls_from_selection()
        self._render()

    def _rotate_selected(self, angle_degrees: float) -> None:
        region = self.state.regions[self.state.selected_index]
        region.corners = _rotate_quad(
            region.corners,
            angle_degrees,
        )
        self._render()

    def _resize_selected(self, delta_width: float, delta_height: float) -> None:
        region = self.state.regions[self.state.selected_index]
        region.corners = _resize_quad(region.corners, delta_width=delta_width, delta_height=delta_height)
        self._render()

    def _on_margin_x_change(self, value: str) -> None:
        region = self.state.regions[self.state.selected_index]
        region.crop_margin_x = int(float(value))
        self._render()

    def _on_margin_y_change(self, value: str) -> None:
        region = self.state.regions[self.state.selected_index]
        region.crop_margin_y = int(float(value))
        self._render()

    def _on_zoom_change(self, value: str) -> None:
        self._set_zoom(float(value) / 100.0)

    def _reset_zoom(self) -> None:
        self._set_zoom(1.0)
        self.canvas.xview_moveto(0.0)
        self.canvas.yview_moveto(0.0)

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
