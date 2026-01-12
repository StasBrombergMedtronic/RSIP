from __future__ import annotations

import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Optional

import matplotlib
import numpy as np
import matplotlib.patches as mpatches
from matplotlib.collections import LineCollection
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from scipy.ndimage import binary_erosion, distance_transform_edt

from rsip.src.centerlines.centerlines import (
    EndpointMethod,
    LungPathsFinder,
    TargetMethod,
    VelocityInSeg,
)
from rsip.src.centerlines.volume_tree_utils import write_volume_tree_list
from rsip.obliqe_seg_gui.graph_nav import GraphNavigator, load_graph
from rsip.obliqe_seg_gui.reslice import SlicePlane, reslice_plane
from rsip.obliqe_seg_gui.segmentation_edit import (
    apply_circle_paint,
    apply_flood_fill_on_slice,
)
from rsip.obliqe_seg_gui.volume_io import load_nifti_np, save_nifti_np


matplotlib.use('TkAgg')


@dataclass
class AppState:
    ct_volume: Optional[np.ndarray] = None
    seg_volume: Optional[np.ndarray] = None
    affine: Optional[np.ndarray] = None
    case_dir: Optional[Path] = None
    navigator: Optional[GraphNavigator] = None
    current_offset: float = 0.0
    show_seg: bool = True
    show_max_circle: bool = False
    last_plane: Optional[SlicePlane] = None
    seg_label: int = 3
    window_low: float = 0.0
    window_high: float = 0.0


class ObliqueSegGui:
    def __init__(self) -> None:
        self.state = AppState()
        self.root = tk.Tk()
        self.root.title('Oblique Slice Segmentation')
        self.radius_var = tk.DoubleVar(value=5.0)
        self.seg_label_var = tk.IntVar(value=3)
        self.window_low_var = tk.DoubleVar(value=0.0)
        self.window_high_var = tk.DoubleVar(value=255.0)
        self.flood_tol_var = tk.DoubleVar(value=90.0)
        self.centerline_mode_var = tk.StringVar(value='airways')
        self.hover_circle: Optional[object] = None
        self.is_painting: bool = False
        self.paint_add: bool = True
        self.last_paint_point: Optional[tuple[float, float]] = None
        self.undo_stack: list[np.ndarray] = []
        self.last_hover_mask: Optional[np.ndarray] = None
        self.last_hover_center: Optional[tuple[int, int]] = None

        self.fig = Figure(figsize=(7, 7))
        self.ax = self.fig.add_subplot(111)
        self.ax.axis('off')
        self.canvas: Optional[FigureCanvasTkAgg] = None

        self.map_fig = Figure(figsize=(3.5, 3.5), facecolor='black')
        self.map_ax = self.map_fig.add_subplot(111, projection='3d')
        self.map_ax.set_facecolor('black')
        self.map_fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
        self.map_canvas: Optional[FigureCanvasTkAgg] = None
        self.map_overlay: Optional[tk.Toplevel] = None
        self.map_overlay_canvas: Optional[FigureCanvasTkAgg] = None
        self.map_points: Optional[np.ndarray] = None
        self.map_ids: list[str] = []

        self._build_layout()
        self.seg_label_var.trace_add('write', self.on_seg_label_change)
        self.bind_shortcuts()

    # UI layout -----------------------------------------------------------------
    def _build_layout(self) -> None:
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(0, weight=1)

        sidebar = ttk.Frame(self.root, padding=10)
        sidebar.grid(row=0, column=0, sticky='ns')

        ttk.Button(sidebar, text='Load case', command=self.load_case).pack(
            fill='x', pady=2
        )
        nav_row = ttk.Frame(sidebar)
        nav_row.pack(fill='x', pady=2)
        ttk.Button(nav_row, text='Prev (s)', command=self.on_prev).pack(side='left', expand=True, fill='x')
        ttk.Button(nav_row, text='Next (w)', command=self.on_next).pack(side='left', expand=True, fill='x')
        endpoint_row = ttk.Frame(sidebar)
        endpoint_row.pack(fill='x', pady=2)
        ttk.Button(endpoint_row, text='Prev endpoint (t)', command=self.on_prev_endpoint).pack(
            side='left', expand=True, fill='x'
        )
        ttk.Button(endpoint_row, text='Next endpoint (r)', command=self.on_next_endpoint).pack(
            side='left', expand=True, fill='x'
        )
        ttk.Label(sidebar, text='Centerline mode').pack(anchor='w', pady=(6, 0))
        radio_row = ttk.Frame(sidebar)
        radio_row.pack(fill='x')
        ttk.Radiobutton(
            radio_row,
            text='Airways',
            variable=self.centerline_mode_var,
            value='airways',
        ).pack(side='left', expand=True, fill='x')
        ttk.Radiobutton(
            radio_row,
            text='Vessels',
            variable=self.centerline_mode_var,
            value='vessels',
        ).pack(side='left', expand=True, fill='x')
        ttk.Button(sidebar, text='Recompute centerline', command=self.recompute_centerline).pack(
            fill='x', pady=4
        )
        ttk.Button(sidebar, text='Show/Hide seg (a)', command=self.toggle_seg).pack(
            fill='x', pady=2
        )
        ttk.Label(sidebar, text='Paint radius').pack(anchor='w')
        self.radius_label = ttk.Label(sidebar, text=f'{self.radius_var.get():.1f}')
        self.radius_label.pack(anchor='w')
        ttk.Scale(
            sidebar,
            from_=0.2,
            to=30,
            orient='horizontal',
            variable=self.radius_var,
            command=lambda _v: self.on_radius_change(),
        ).pack(fill='x', pady=2)
        ttk.Label(sidebar, text='Contrast window').pack(anchor='w')
        ttk.Label(sidebar, text='Low').pack(anchor='w')
        ttk.Scale(
            sidebar,
            from_=-1000,
            to=3000,
            orient='horizontal',
            variable=self.window_low_var,
            command=lambda _v: self.on_contrast_change(),
        ).pack(fill='x', pady=1)
        ttk.Label(sidebar, text='High').pack(anchor='w')
        ttk.Scale(
            sidebar,
            from_=-1000,
            to=3000,
            orient='horizontal',
            variable=self.window_high_var,
            command=lambda _v: self.on_contrast_change(),
        ).pack(fill='x', pady=4)
        ttk.Label(sidebar, text='Flood threshold').pack(anchor='w')
        self.flood_tol_label = ttk.Label(sidebar, text=f'{self.flood_tol_var.get():.1f}')
        self.flood_tol_label.pack(anchor='w')
        ttk.Scale(
            sidebar,
            from_=1.0,
            to=500.0,
            orient='horizontal',
            variable=self.flood_tol_var,
            command=lambda _v: self.on_flood_tol_change(),
        ).pack(fill='x', pady=2)
        ttk.Button(sidebar, text='Flood fill', command=self.apply_flood_fill).pack(
            fill='x', pady=2
        )
        ttk.Label(sidebar, text='Seg label (graph)').pack(anchor='w')
        ttk.Entry(sidebar, textvariable=self.seg_label_var).pack(fill='x', pady=2)
        ttk.Button(sidebar, text='Save', command=self.save_seg).pack(fill='x', pady=8)
        ttk.Label(sidebar, text='Graph map').pack(anchor='w')
        self.map_canvas = FigureCanvasTkAgg(self.map_fig, master=sidebar)
        self.map_canvas.mpl_connect('button_press_event', self.on_map_click)
        self.map_canvas.mpl_connect('scroll_event', self.on_map_scroll)
        self.map_canvas.get_tk_widget().pack(fill='both', expand=True, pady=4)

        center_frame = ttk.Frame(self.root)
        center_frame.grid(row=0, column=1, sticky='nsew')
        center_frame.rowconfigure(0, weight=1)
        center_frame.columnconfigure(0, weight=1)
        self.canvas = FigureCanvasTkAgg(self.fig, master=center_frame)
        self.canvas.mpl_connect('button_press_event', self.on_button_press)
        self.canvas.mpl_connect('button_release_event', self.on_button_release)
        self.canvas.mpl_connect('scroll_event', self.on_scroll)
        self.canvas.mpl_connect('motion_notify_event', self.on_mouse_move)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky='nsew')

    def bind_shortcuts(self) -> None:
        # bind_all so shortcuts also work when the 3D overlay is focused
        self.root.bind_all('w', lambda _e: self.on_next())
        self.root.bind_all('s', lambda _e: self.on_prev())
        self.root.bind_all('r', lambda _e: self.on_next_endpoint())
        self.root.bind_all('t', lambda _e: self.on_prev_endpoint())
        self.root.bind_all('a', lambda _e: self.toggle_seg())
        self.root.bind_all('z', lambda _e: self.toggle_max_circle())
        self.root.bind_all('<Control-z>', lambda _e: self.undo_last())

    # Data loading --------------------------------------------------------------
    def load_case(self) -> None:
        folder = filedialog.askdirectory(title='Select case folder')
        if not folder:
            return
        folder_path = Path(folder)
        ct_path = folder_path / 'ctvolume.nii.gz'
        seg_path = folder_path / 'pred_seg.nii.gz'
        graph_path = folder_path / 'skeleton_graph_128.graph'
        if not ct_path.exists() or not seg_path.exists() or not graph_path.exists():
            messagebox.showerror(
                'Missing files',
                'Expected ctvolume.nii.gz, pred_seg.nii.gz, and skeleton_graph_128.graph',
            )
            return
        try:
            ct_vol, affine = load_nifti_np(ct_path)
            seg_vol, _ = load_nifti_np(seg_path)
            navigator = load_graph(graph_path)
        except Exception as exc:
            messagebox.showerror('Load failed', str(exc))
            return
        if ct_vol.shape != seg_vol.shape:
            messagebox.showerror(
                'Shape mismatch',
                f'CT shape {ct_vol.shape} != segmentation shape {seg_vol.shape}',
            )
            return

        self.state = AppState(
            ct_volume=ct_vol.astype(np.float32),
            seg_volume=seg_vol.astype(np.uint8),
            affine=affine,
            case_dir=folder_path,
            navigator=navigator,
            current_offset=0.0,
            show_seg=True,
            show_max_circle=False,
            seg_label=int(self.seg_label_var.get()),
            window_low=float(np.percentile(ct_vol, 5)),
            window_high=float(np.percentile(ct_vol, 95)),
        )
        self.window_low_var.set(self.state.window_low)
        self.window_high_var.set(self.state.window_high)
        self.on_radius_change()
        # choose first node with parent
        first_with_parent = next(
            (n for n in navigator.nodes.values() if n.parent_id is not None),
            navigator.current,
        )
        navigator.current_id = first_with_parent.node_id
        navigator.visited = {navigator.root_id, navigator.current_id}
        self.refresh_map()
        self.update_slice(reset_scroll=True)

    # Navigation ----------------------------------------------------------------
    def on_next(self) -> None:
        if self.state.navigator is None:
            return
        self.state.current_offset = 0.0
        self.state.navigator.next()
        self.update_slice(reset_scroll=True)

    def on_prev(self) -> None:
        if self.state.navigator is None:
            return
        self.state.current_offset = 0.0
        self.state.navigator.prev()
        self.update_slice(reset_scroll=True)

    def _preorder_ids(self) -> list[str]:
        if self.state.navigator is None:
            return []
        nav = self.state.navigator
        order: list[str] = []

        def walk(node_id: str) -> None:
            order.append(node_id)
            for child_id in nav.nodes[node_id].children:
                walk(child_id)

        walk(nav.root_id)
        return order

    def _endpoint_ids(self) -> list[str]:
        if self.state.navigator is None:
            return []
        nav = self.state.navigator
        order = self._preorder_ids()
        return [nid for nid in order if len(nav.nodes[nid].children) == 0]

    def on_next_endpoint(self) -> None:
        if self.state.navigator is None:
            return
        nav = self.state.navigator
        endpoints = self._endpoint_ids()
        if not endpoints:
            return
        preorder = self._preorder_ids()
        try:
            cur_idx = preorder.index(nav.current_id)
        except ValueError:
            cur_idx = -1
        # find first endpoint after current position
        target = None
        for nid in endpoints:
            if preorder.index(nid) > cur_idx:
                target = nid
                break
        if target is None:
            target = endpoints[0]
        nav.jump_to(target)
        self.state.current_offset = 0.0
        self.update_slice(reset_scroll=True)

    def on_prev_endpoint(self) -> None:
        if self.state.navigator is None:
            return
        nav = self.state.navigator
        endpoints = self._endpoint_ids()
        if not endpoints:
            return
        preorder = self._preorder_ids()
        try:
            cur_idx = preorder.index(nav.current_id)
        except ValueError:
            cur_idx = 10**9
        target = None
        for nid in reversed(endpoints):
            if preorder.index(nid) < cur_idx:
                target = nid
                break
        if target is None:
            target = endpoints[-1]
        nav.jump_to(target)
        self.state.current_offset = 0.0
        self.update_slice(reset_scroll=True)

    def recompute_centerline(self) -> None:
        st = self.state
        if (
            st.ct_volume is None
            or st.seg_volume is None
            or st.affine is None
            or st.case_dir is None
        ):
            messagebox.showerror('Centerline', 'Load a case before recomputing centerlines.')
            return

        mode = self.centerline_mode_var.get()
        if mode == 'airways':
            tube_label = 3
            path_finder = LungPathsFinder(
                target_map_boundary_dist=5,
                is_distance_in_voxels=True,
                velocity_in_seg=VelocityInSeg.DIST_FROM_BOUNDARY,
                endpoints_method=EndpointMethod.LOCAL_MAX_DIST,
                target_method=TargetMethod.LUNG_AND_DIST,
                split_tree_to_ccs=False,
            )
        else:
            tube_label = 2
            path_finder = LungPathsFinder(
                target_map_boundary_dist=5,
                is_distance_in_voxels=True,
                endpoints_method=EndpointMethod.LOCAL_MAX_DIST,
                target_method=TargetMethod.LUNG_SEG,
                split_tree_to_ccs=True,
            )

        tube_seg = (st.seg_volume == tube_label).astype(np.uint8)
        lung_seg = (st.seg_volume == 1).astype(np.uint8)

        try:
            results = path_finder.run(st.ct_volume, tube_seg, st.affine, lung_seg=lung_seg)
            volume_trees = results.get('volume_tree', [])
            if not volume_trees:
                messagebox.showwarning('Centerline', 'No centerline was generated.')
                return
            write_volume_tree_list(volume_trees, st.affine, st.case_dir)
            graph_path = st.case_dir / 'skeleton_graph_128.graph'
            navigator = load_graph(graph_path)
            st.navigator = navigator
            st.current_offset = 0.0
            self.radius_var.set(st.navigator.current.radius)
            self.on_radius_change()
            self.refresh_map()
            self.update_slice(reset_scroll=True)
            messagebox.showinfo('Centerline', 'Recomputed centerline and reloaded graph.')
        except Exception as exc:
            messagebox.showerror('Centerline failed', str(exc))

    # Rendering -----------------------------------------------------------------
    def _compute_plane(self) -> Optional[SlicePlane]:
        st = self.state
        if st.navigator is None or st.ct_volume is None:
            return None
        node = st.navigator.current
        parent = (
            st.navigator.nodes[node.parent_id]
            if node.parent_id is not None
            else None
        )
        normal = node.point - parent.point if parent is not None else np.array(
            [0.0, 0.0, 1.0]
        )
        n_norm = np.linalg.norm(normal)
        if n_norm < 1e-6:
            normal = np.array([0.0, 0.0, 1.0])
        center = node.point + st.current_offset * (normal / max(n_norm, 1e-6))
        plane = reslice_plane(
            st.ct_volume, center=center, normal=normal, order=1, size=100
        )
        seg_plane = reslice_plane(
            st.seg_volume, center=center, normal=normal, order=0, size=100
        )
        # reuse seg coords but with ct intensities
        mask = seg_plane.image == st.seg_label
        plane = SlicePlane(
            image=plane.image,
            mask=mask,
            index_map=seg_plane.index_map,
            center=plane.center,
            normal=plane.normal,
            spacing=plane.spacing,
            basis_u=plane.basis_u,
            basis_v=plane.basis_v,
        )
        st.last_plane = plane
        return plane

    def _draw_max_circle(self, mask: np.ndarray, ax) -> None:
        if not mask.any():
            return
        dist = distance_transform_edt(mask)
        cy, cx = np.unravel_index(np.argmax(dist), dist.shape)
        radius = dist[cy, cx]
        circ = mpatches.Circle(
            (cx, cy), radius=radius, fill=False, color='yellow', linewidth=1.2
        )
        ax.add_patch(circ)

    def update_slice(self, reset_scroll: bool = False) -> None:
        if reset_scroll:
            self.state.current_offset = 0.0
            if self.state.navigator is not None:
                self.radius_var.set(self.state.navigator.current.radius)
                self.on_radius_change()
        plane = self._compute_plane()
        if plane is None:
            return
        self.ax.clear()
        disp = self._apply_window(plane.image)
        self.ax.imshow(disp, cmap='gray', vmin=0, vmax=255, interpolation='nearest')
        if self.state.show_seg:
            overlay = np.ma.masked_where(~plane.mask, plane.mask)
            self.ax.imshow(
                overlay,
                cmap='spring',
                alpha=0.35,
                vmin=0,
                vmax=1,
                interpolation='nearest',
            )
        if self.state.show_max_circle:
            self._draw_max_circle(plane.mask, self.ax)
        # reset hover marker on redraw
        if self.is_painting and self.last_hover_mask is not None:
            self._draw_hover_mask(self.last_hover_mask, center=self.last_hover_center)
        else:
            self._clear_hover()
        self.ax.axis('off')
        self.canvas.draw()
        self.refresh_map()

    def refresh_map(self) -> None:
        if self.state.navigator is None:
            self.map_ax.clear()
            self.map_canvas.draw()
            return
        nodes = list(self.state.navigator.nodes.values())
        points = np.stack([n.point for n in nodes], axis=0)
        self.map_points = points
        self.map_ids = [n.node_id for n in nodes]
        colors = []
        for n in nodes:
            if n.node_id == self.state.navigator.current_id:
                colors.append('green')
            elif n.node_id in self.state.navigator.visited:
                colors.append('#ff9999')
            else:
                colors.append('red')

        def draw(ax, marker_size: int) -> None:
            ax.clear()
            ax.set_facecolor('black')
            # draw edges
            segments = []
            for n in nodes:
                if n.parent_id is None:
                    continue
                parent = self.state.navigator.nodes[n.parent_id]
                segments.append(
                    [
                        (n.point[2], n.point[1], n.point[0]),
                        (parent.point[2], parent.point[1], parent.point[0]),
                    ]
                )
            if segments:
                lc = Line3DCollection(segments, colors='#888888', linewidths=0.8)
                ax.add_collection3d(lc)
            ax.scatter(points[:, 2], points[:, 1], points[:, 0], c=colors, s=marker_size)
            ax.set_axis_off()

        draw(self.map_ax, marker_size=12)
        self.map_canvas.draw()
        if self.map_overlay_canvas is not None:
            overlay_ax = self.map_overlay_canvas.figure.axes[0]
            draw(overlay_ax, marker_size=20)
            self.map_overlay_canvas.draw()

    # Segmentation editing ------------------------------------------------------
    def _brush_mask(self, y: int, x: int, radius: float) -> np.ndarray:
        h, w, _ = self.state.last_plane.index_map.shape
        y = int(np.clip(y, 0, h - 1))
        x = int(np.clip(x, 0, w - 1))
        center_vox = np.rint(self.state.last_plane.index_map[y, x]).astype(int)
        r = int(np.ceil(radius))
        z_min = max(center_vox[0] - r, 0)
        z_max = min(center_vox[0] + r, self.state.seg_volume.shape[0] - 1)
        y_min = max(center_vox[1] - r, 0)
        y_max = min(center_vox[1] + r, self.state.seg_volume.shape[1] - 1)
        x_min = max(center_vox[2] - r, 0)
        x_max = min(center_vox[2] + r, self.state.seg_volume.shape[2] - 1)

        zz, yy, xx = np.ogrid[z_min : z_max + 1, y_min : y_max + 1, x_min : x_max + 1]
        sphere = (zz - center_vox[0]) ** 2 + (yy - center_vox[1]) ** 2 + (xx - center_vox[2]) ** 2 <= float(
            radius
        ) ** 2

        idx_map_int = np.rint(self.state.last_plane.index_map).astype(int)
        mask = np.zeros((h, w), dtype=bool)
        valid = (
            (idx_map_int[..., 0] >= z_min)
            & (idx_map_int[..., 0] <= z_max)
            & (idx_map_int[..., 1] >= y_min)
            & (idx_map_int[..., 1] <= y_max)
            & (idx_map_int[..., 2] >= x_min)
            & (idx_map_int[..., 2] <= x_max)
        )
        if valid.any():
            vz = idx_map_int[..., 0][valid] - z_min
            vy = idx_map_int[..., 1][valid] - y_min
            vx = idx_map_int[..., 2][valid] - x_min
            mask_vals = sphere[vz, vy, vx]
            mask[valid] = mask_vals
        return mask

    def _paint_at(self, x: float, y: float, add: bool, refresh: bool = True) -> None:
        if self.state.last_plane is None or self.state.seg_volume is None:
            return
        radius = max(0.2, float(self.radius_var.get()))
        mask = self._brush_mask(int(y), int(x), radius)
        apply_circle_paint(
            self.state.seg_volume,
            self.state.last_plane.index_map,
            center_px=(int(y), int(x)),
            radius=radius,
            add=add,
            label_value=self.state.seg_label,
            mask_2d=mask,
        )
        if refresh:
            self.update_slice()

    def _paint_stroke(self, x: float, y: float, add: bool) -> None:
        if self.state.last_plane is None or self.state.seg_volume is None:
            return
        radius = max(0.2, float(self.radius_var.get()))
        if self.last_paint_point is None:
            self._paint_at(x, y, add, refresh=False)
            self.last_paint_point = (x, y)
            self.update_slice()
            return
        lx, ly = self.last_paint_point
        dx, dy = x - lx, y - ly
        dist = float(np.hypot(dx, dy))
        steps = max(int(dist / max(radius * 0.5, 1.0)), 1)
        for t in np.linspace(0.0, 1.0, steps + 1):
            cx = lx + dx * t
            cy = ly + dy * t
            self._paint_at(cx, cy, add, refresh=False)
        self.last_paint_point = (x, y)
        self.update_slice()

    def on_button_press(self, event) -> None:
        if event.inaxes != self.ax or self.state.last_plane is None:
            return
        if self.state.seg_volume is None:
            return
        if event.button == 1:
            add = True
        elif event.button == 3:
            add = False
        else:
            return
        if event.xdata is None or event.ydata is None:
            return
        if self.state.seg_volume is not None:
            self.undo_stack.append(self.state.seg_volume.copy())
        self.is_painting = True
        self.paint_add = add
        self._paint_stroke(event.xdata, event.ydata, add)

    def on_scroll(self, event) -> None:
        if self.state.navigator is None:
            return
        step = getattr(event, 'step', 1.0) or 1.0
        direction = 1 if event.button == 'up' or step > 0 else -1
        key = getattr(event, 'key', '') or ''
        gui_state = getattr(getattr(event, 'guiEvent', None), 'state', 0)
        shift_pressed = ('shift' in key.lower()) or (gui_state & 0x0001)
        if shift_pressed:
            # adjust radius with shift + scroll (do not move slices)
            cur = float(self.radius_var.get())
            cur += direction * 0.5
            cur = max(0.2, cur)
            self.radius_var.set(cur)
            self.on_radius_change()
            if self.last_hover_center is not None:
                cy, cx = self.last_hover_center
                mask = self._brush_mask(cy, cx, cur)
                self._draw_hover_mask(mask, center=(cy, cx))
                self.canvas.draw_idle()
            return
        self.state.current_offset += direction
        self.update_slice()

    def on_button_release(self, event) -> None:
        self.is_painting = False
        self.last_paint_point = None

    def on_mouse_move(self, event) -> None:
        if event.inaxes != self.ax or self.state.last_plane is None:
            if self.hover_circle is not None:
                self._clear_hover()
                self.canvas.draw_idle()
            return
        if event.xdata is None or event.ydata is None:
            return
        if self.is_painting:
            self._paint_stroke(event.xdata, event.ydata, self.paint_add)
        radius = max(0.2, float(self.radius_var.get()))
        cy, cx = int(event.ydata), int(event.xdata)
        mask = self._brush_mask(cy, cx, radius)
        self._draw_hover_mask(mask, center=(cy, cx))
        self.canvas.draw_idle()

    def _draw_hover_mask(self, mask: np.ndarray, center: Optional[tuple[int, int]] = None) -> None:
        self._clear_hover()
        if center is not None:
            self.last_hover_center = center
        self.last_hover_mask = mask
        h, w = mask.shape
        segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
        # vertical internal boundaries
        for y in range(h):
            row = mask[y, :]
            diff = row[:-1] != row[1:]
            js = np.where(diff)[0] + 1
            for j in js:
                x = j - 0.5
                segments.append(((x, y - 0.5), (x, y + 0.5)))
        # horizontal internal boundaries
        for x in range(w):
            col = mask[:, x]
            diff = col[:-1] != col[1:]
            ys = np.where(diff)[0] + 1
            for i in ys:
                y = i - 0.5
                segments.append(((x - 0.5, y), (x + 0.5, y)))
        # outer boundaries for masked pixels on the edges
        left_rows = np.where(mask[:, 0])[0]
        for y in left_rows:
            segments.append(((-0.5, y - 0.5), (-0.5, y + 0.5)))
        right_rows = np.where(mask[:, w - 1])[0]
        for y in right_rows:
            segments.append(((w - 0.5, y - 0.5), (w - 0.5, y + 0.5)))
        top_cols = np.where(mask[0, :])[0]
        for x in top_cols:
            segments.append(((x - 0.5, -0.5), (x + 0.5, -0.5)))
        bottom_cols = np.where(mask[h - 1, :])[0]
        for x in bottom_cols:
            segments.append(((x - 0.5, h - 0.5), (x + 0.5, h - 0.5)))

        if segments:
            lc = LineCollection(
                segments,
                colors='red',
                linewidths=0.8,
                antialiased=False,
                capstyle='butt',
                joinstyle='miter',
            )
            self.hover_circle = self.ax.add_collection(lc)

    def toggle_seg(self) -> None:
        self.state.show_seg = not self.state.show_seg
        self.update_slice()

    def toggle_max_circle(self) -> None:
        self.state.show_max_circle = not self.state.show_max_circle
        self.update_slice()

    def on_contrast_change(self) -> None:
        low = float(self.window_low_var.get())
        high = float(self.window_high_var.get())
        if high <= low:
            high = low + 1e-3
            self.window_high_var.set(high)
        self.state.window_low = low
        self.state.window_high = high
        if self.state.last_plane is not None:
            self.update_slice()

    def on_radius_change(self) -> None:
        try:
            r = float(self.radius_var.get())
        except Exception:
            return
        self.radius_label.config(text=f'{r:.1f}')
        if self.last_hover_center is not None and self.state.last_plane is not None:
            cy, cx = self.last_hover_center
            mask = self._brush_mask(cy, cx, r)
            self._draw_hover_mask(mask, center=(cy, cx))
            self.canvas.draw_idle()
        elif self.state.last_plane is not None:
            self.update_slice()

    def on_seg_label_change(self, *_args) -> None:
        try:
            new_label = int(self.seg_label_var.get())
        except Exception:
            return
        self.state.seg_label = new_label
        if self.state.last_plane is not None:
            self.update_slice()

    def on_flood_tol_change(self) -> None:
        try:
            tol = float(self.flood_tol_var.get())
        except Exception:
            return
        self.flood_tol_label.config(text=f'{tol:.1f}')

    def apply_flood_fill(self) -> None:
        if self.state.last_plane is None or self.state.seg_volume is None:
            return
        tol = max(0.0, float(self.flood_tol_var.get()))
        apply_flood_fill_on_slice(
            self.state.seg_volume,
            self.state.last_plane.image,
            self.state.last_plane.index_map,
            seed_px=(self.state.last_plane.image.shape[0] // 2, self.state.last_plane.image.shape[1] // 2),
            tolerance=tol,
            label_value=self.state.seg_label,
        )
        self.update_slice()

    def save_seg(self) -> None:
        if self.state.seg_volume is None or self.state.affine is None:
            return
        out_path = self.state.case_dir / 'fixed_seg.nii.gz'
        save_nifti_np(out_path, self.state.seg_volume, self.state.affine)
        messagebox.showinfo('Saved', f'Wrote {out_path}')

    def _apply_window(self, image: np.ndarray) -> np.ndarray:
        """
        Clip and scale the CT slice into 0-255 using the current window settings.
        """
        low = self.state.window_low
        high = self.state.window_high
        if high <= low:
            high = low + 1e-3
        scaled = (image - low) / (high - low)
        scaled = np.clip(scaled, 0.0, 1.0) * 255.0
        return scaled.astype(np.uint8)

    def undo_last(self) -> None:
        if not self.undo_stack:
            return
        last = self.undo_stack.pop()
        if self.state.seg_volume is not None:
            self.state.seg_volume[...] = last
            self.update_slice()

    def _clear_hover(self) -> None:
        if self.hover_circle is None:
            return
        try:
            self.hover_circle.remove()
        except Exception:
            collections = getattr(self.hover_circle, 'collections', None)
            if collections:
                for coll in collections:
                    try:
                        coll.remove()
                    except Exception:
                        pass
        self.hover_circle = None
        self.last_hover_mask = None
        self.last_hover_center = None

    # Map interactions ----------------------------------------------------------
    def _closest_point_on_map(self, event, ax) -> Optional[str]:
        if self.map_points is None:
            return None
        xs, ys, zs = self.map_points[:, 2], self.map_points[:, 1], self.map_points[:, 0]
        x2d, y2d, _ = proj3d.proj_transform(xs, ys, zs, ax.get_proj())
        pts = ax.transData.transform(np.vstack([x2d, y2d]).T)
        diff = pts - np.array([[event.x, event.y]])
        dist = np.hypot(diff[:, 0], diff[:, 1])
        idx = np.argmin(dist)
        if dist[idx] < 15:
            return self.map_ids[idx]
        return None

    def on_map_click(self, event) -> None:
        if not getattr(event, 'dblclick', False):
            return
        if event.inaxes != self.map_ax:
            self.toggle_map_overlay()
            return
        target_id = self._closest_point_on_map(event, self.map_ax)
        if target_id and self.state.navigator is not None:
            self.state.navigator.jump_to(target_id)
            self.state.current_offset = 0.0
            self.update_slice(reset_scroll=True)
        else:
            self.toggle_map_overlay()

    def toggle_map_overlay(self) -> None:
        if self.map_overlay is not None:
            self.map_overlay.destroy()
            self.map_overlay = None
            self.map_overlay_canvas = None
            return
        self.map_overlay = tk.Toplevel(self.root)
        self.map_overlay.title('Graph map')
        self.map_overlay.protocol('WM_DELETE_WINDOW', self.toggle_map_overlay)
        fig = Figure(figsize=(5, 5), facecolor='black')
        ax = fig.add_subplot(111, projection='3d')
        ax.set_facecolor('black')
        fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
        self.map_overlay_canvas = FigureCanvasTkAgg(fig, master=self.map_overlay)
        self.map_overlay_canvas.get_tk_widget().pack(fill='both', expand=True)
        self.map_overlay_canvas.mpl_connect(
            'button_press_event', self.on_map_overlay_click
        )
        self.map_overlay_canvas.mpl_connect(
            'scroll_event', self.on_map_overlay_scroll
        )
        self.refresh_map()

    def on_map_overlay_click(self, event) -> None:
        if not getattr(event, 'dblclick', False):
            return
        ax = self.map_overlay_canvas.figure.axes[0]
        target_id = self._closest_point_on_map(event, ax)
        if target_id and self.state.navigator is not None:
            self.state.navigator.jump_to(target_id)
            self.state.current_offset = 0.0
            self.update_slice(reset_scroll=True)
        else:
            self.toggle_map_overlay()

    def _map_zoom(self, fig_canvas: FigureCanvasTkAgg, event) -> None:
        ax = fig_canvas.figure.axes[0]
        direction = 1 if getattr(event, 'step', 1) > 0 or getattr(event, 'button', '') == 'up' else -1
        scale = 0.9 if direction > 0 else 1.1
        xmin, xmax = ax.get_xlim3d()
        ymin, ymax = ax.get_ylim3d()
        zmin, zmax = ax.get_zlim3d()
        cx = (xmin + xmax) / 2.0
        cy = (ymin + ymax) / 2.0
        cz = (zmin + zmax) / 2.0
        dx = (xmax - xmin) * scale * 0.5
        dy = (ymax - ymin) * scale * 0.5
        dz = (zmax - zmin) * scale * 0.5
        ax.set_xlim3d(cx - dx, cx + dx)
        ax.set_ylim3d(cy - dy, cy + dy)
        ax.set_zlim3d(cz - dz, cz + dz)
        fig_canvas.draw_idle()

    def on_map_scroll(self, event) -> None:
        self._map_zoom(self.map_canvas, event)

    def on_map_overlay_scroll(self, event) -> None:
        self._map_zoom(self.map_overlay_canvas, event)

    # Event loop ----------------------------------------------------------------
    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    gui = ObliqueSegGui()
    gui.run()


if __name__ == '__main__':
    main()
