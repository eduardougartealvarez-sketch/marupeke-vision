"""
Aplicación de escritorio para detección automática de tableros Marupeke (6x6 a 10x10)
mediante visión por computador clásica, con cuatro modos interactivos y herramientas CV:
  1. Realidad Aumentada (AR): superpone la solución en perspectiva sobre el tablero.
  2. Tutor Paso a Paso (Pistas AR): guía las deducciones lógicas una a una en perspectiva.
  3. Robot en Realidad Virtual (AR/VR): un brazo Franka Panda 3D aparece sobre la
     imagen resolviendo el tablero pieza a pieza en tiempo real.
  4. Simulador 3D (PyBullet): abre la simulación física completa en ventana independiente.
  + Inspector CV 2x2, tríada de ejes 3D (PnP) + flujo óptico, y detección de errores 3-en-raya.
"""

from __future__ import annotations

import argparse
import datetime
import json
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import filedialog, font as tkfont

from classical_cv_studio import (
    OpticalTelemetry,
    compute_optical_metrics,
    draw_3d_axes_and_flow,
    draw_violation_overlay,
    render_cv_inspector_mosaic,
    render_tutor_step_overlay,
)
from marupeke_solver import (
    BLOCK,
    CIRCLE,
    CROSS,
    EMPTY,
    MoveExplanation,
    SolveResult,
    build_move_explanations,
    solve_marupeke,
    validate_board,
)
from marupeke_vision import (
    CAMERA_GRID_CANDIDATES,
    VisionResult,
    _is_valid_quad,
    _order_quad_points,
    detect_board_quad_fast,
    draw_ar_quad_frame,
    extract_board_from_frame,
    render_ar_solution_overlay,
    verify_board_quad_present,
)
from vr_robot_ar import VRProgress, VirtualRobotAREngine

APP_DIR = Path(__file__).resolve().parent
PICK_AND_PLACE_SCRIPT = APP_DIR / "pick_and_place.py"
CAPTURES_DIR = APP_DIR / "captures"

# Paleta Slate-Dark Studio
BG_MAIN = "#0b0f19"
BG_CARD = "#131a29"
BG_CARD_ALT = "#182135"
BG_VIEWPORT = "#070a12"
BORDER_SUBTLE = "#1f293d"
BORDER_MUTED = "#2c3954"
TEXT_PRIMARY = "#f8fafc"
TEXT_SECONDARY = "#94a3b8"
TEXT_MUTED = "#64748b"
ACCENT_EMERALD = "#10b981"
ACCENT_VIOLET = "#8b5cf6"
ACCENT_BLUE = "#3b82f6"
ACCENT_AMBER = "#f59e0b"
ACCENT_CYAN = "#06b6d4"
ACCENT_RED = "#ef4444"


def _smooth_quad(prev_quad: Optional[np.ndarray], new_quad: np.ndarray, alpha: float = 0.48) -> np.ndarray:
    """Suavizado exponencial de las 4 esquinas para estabilizar la superposición AR/VR."""
    ordered = _order_quad_points(new_quad)
    if prev_quad is None or prev_quad.shape != (4, 2):
        return ordered
    max_jump = float(np.max(np.linalg.norm(ordered - prev_quad, axis=1)))
    if max_jump > 35.0:
        return ordered
    return _order_quad_points(alpha * ordered + (1.0 - alpha) * prev_quad)


def _hex_blend(hex_a: str, hex_b: str, t: float) -> str:
    t = max(0.0, min(1.0, t))
    ra, ga, ba = int(hex_a[1:3], 16), int(hex_a[3:5], 16), int(hex_a[5:7], 16)
    rb, gb, bb = int(hex_b[1:3], 16), int(hex_b[3:5], 16), int(hex_b[5:7], 16)
    r = int(round(ra + (rb - ra) * t))
    g = int(round(ga + (gb - ga) * t))
    b = int(round(ba + (bb - ba) * t))
    return f"#{r:02x}{g:02x}{b:02x}"


def _rounded_rect_points(x0: float, y0: float, x1: float, y1: float, r: float) -> List[float]:
    r = min(r, (x1 - x0) * 0.5, (y1 - y0) * 0.5)
    return [
        x0 + r, y0,
        x1 - r, y0,
        x1, y0,
        x1, y0 + r,
        x1, y1 - r,
        x1, y1,
        x1 - r, y1,
        x0 + r, y1,
        x0, y1,
        x0, y1 - r,
        x0, y0 + r,
        x0, y0,
    ]


def export_board_json(solve_result: SolveResult, out_dir: Optional[Path] = None) -> Path:
    """Exporta el tablero inicial y su solución a un JSON temporal para pick_and_place.py."""
    if not solve_result.solved or solve_result.solution is None:
        raise ValueError("No hay una solución válida para exportar al simulador.")

    payload = {
        "initial_board": solve_result.initial_board,
        "solution": solve_result.solution,
        "move_order": [[int(r), int(c), str(sym)] for r, c, sym in solve_result.move_order],
        "num_solutions": int(solve_result.num_solutions),
    }
    fd, tmp_name = tempfile.mkstemp(
        prefix="marupeke_board_",
        suffix=".json",
        dir=str(out_dir) if out_dir is not None else None,
    )
    tmp_path = Path(tmp_name)
    with open(fd, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    return tmp_path


@dataclass
class ControllerSnapshot:
    active_mode: str  # "scan", "ar", "tutor", "vr_robot"
    grid_size: Optional[int]
    board_preview: Optional[List[List[str]]]
    solution_preview: Optional[List[List[str]]]
    solvable: bool
    has_detection: bool
    status_text: str
    status_kind: str  # "idle", "detected", "warn", "ar", "tutor", "vr", "error"
    vr_progress: Optional[VRProgress] = None
    telemetry: Optional[OpticalTelemetry] = None
    tutor_step: int = 0
    tutor_total: int = 0
    tutor_reason: str = ""
    tutor_target_cell: Optional[Tuple[int, int]] = None
    has_violation: bool = False


class BoardTrackerController:
    """
    Controlador thread-safe de detección automática (6x6-10x10), estabilización temporal,
    resolución con caché, Tutor paso a paso, seguimiento AR/VR con flujo óptico,
    Inspector CV 2x2 y renderizado estricto (si no hay tablero, no dibuja nada).
    """

    def __init__(self, grace_seconds: float = 0.8, history_len: int = 5) -> None:
        self._lock = threading.Lock()
        self._grace_seconds = grace_seconds
        self._allow_full_image: bool = False
        self._vr_engine = VirtualRobotAREngine()

        # Estado de escaneo automático
        self._board_history: Deque[List[List[str]]] = deque(maxlen=history_len)
        self._history_size: Optional[int] = None
        self._solve_cache: Dict[Tuple[str, ...], SolveResult] = {}

        self._latest_vision: Optional[VisionResult] = None
        self._latest_solve: Optional[SolveResult] = None
        self._latest_stabilized_board: Optional[List[List[str]]] = None
        self._latest_violations: List[Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int], str]] = []
        self._display_quad: Optional[np.ndarray] = None
        self._last_detect_ts: float = 0.0
        self._scan_missed_frames: int = 0

        # Caché breve del último tablero resoluble para clics de botón
        self._valid_vision: Optional[VisionResult] = None
        self._valid_solve: Optional[SolveResult] = None
        self._valid_board: Optional[List[List[str]]] = None
        self._valid_ts: float = 0.0

        # Modo activo ("scan", "ar", "tutor", "vr_robot")
        self._mode: str = "scan"
        self._ar_vision: Optional[VisionResult] = None
        self._ar_solve: Optional[SolveResult] = None
        self._ar_initial_board: Optional[List[List[str]]] = None
        self._ar_quad: Optional[np.ndarray] = None
        self._ar_missed_frames: int = 0

        # Tutor paso a paso
        self._tutor_step: int = 0
        self._tutor_explanations: List[MoveExplanation] = []

        # Flujo óptico + herramientas de visión clásica
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_pts: Optional[np.ndarray] = None
        self._flow_prev_pts: Optional[np.ndarray] = None
        self._flow_curr_pts: Optional[np.ndarray] = None
        self._latest_telemetry: Optional[OpticalTelemetry] = None

        self._inspector_mode: bool = False
        self._axes_flow_overlay: bool = False

    def set_allow_full_image(self, allow_full: bool) -> None:
        with self._lock:
            self._allow_full_image = allow_full

    def set_inspector_mode(self, enabled: bool) -> None:
        with self._lock:
            self._inspector_mode = bool(enabled)

    def is_inspector_mode(self) -> bool:
        with self._lock:
            return self._inspector_mode

    def set_axes_flow_overlay(self, enabled: bool) -> None:
        with self._lock:
            self._axes_flow_overlay = bool(enabled)

    def is_axes_flow_overlay(self) -> bool:
        with self._lock:
            return self._axes_flow_overlay

    def set_vr_speed(self, speed: float) -> None:
        self._vr_engine.set_speed(speed)

    def restart_vr_robot(self) -> None:
        with self._lock:
            is_vr = self._mode == "vr_robot"
        if is_vr:
            self._vr_engine.restart()

    def tutor_next_step(self) -> None:
        with self._lock:
            if self._mode == "tutor" and self._ar_solve is not None:
                total = len(self._ar_solve.move_order)
                if self._tutor_step < total:
                    self._tutor_step += 1

    def tutor_prev_step(self) -> None:
        with self._lock:
            if self._mode == "tutor" and self._tutor_step > 0:
                self._tutor_step -= 1

    def reset(self) -> None:
        """Limpia el modo activo y reinicia el historial de escaneo."""
        self._vr_engine.stop()
        with self._lock:
            self._mode = "scan"
            self._ar_vision = None
            self._ar_solve = None
            self._ar_initial_board = None
            self._ar_quad = None
            self._ar_missed_frames = 0
            self._tutor_step = 0
            self._tutor_explanations = []
            self._prev_gray = None
            self._prev_pts = None
            self._flow_prev_pts = None
            self._flow_curr_pts = None
            self._latest_telemetry = None

            self._board_history.clear()
            self._history_size = None
            self._latest_vision = None
            self._latest_solve = None
            self._latest_stabilized_board = None
            self._latest_violations = []
            self._valid_vision = None
            self._valid_solve = None
            self._valid_board = None
            self._display_quad = None
            self._last_detect_ts = 0.0
            self._scan_missed_frames = 0

    def close(self) -> None:
        self._vr_engine.close()

    def _stabilize_board(self, board: List[List[str]]) -> List[List[str]]:
        n = len(board)
        if self._history_size != n:
            self._board_history.clear()
            self._history_size = n
        self._board_history.append([row[:] for row in board])

        if len(self._board_history) == 1:
            return [row[:] for row in board]

        stabilized: List[List[str]] = []
        for r in range(n):
            row_out: List[str] = []
            for c in range(n):
                votes = Counter(hist[r][c] for hist in self._board_history)
                best_sym, _ = votes.most_common(1)[0]
                row_out.append(best_sym)
            stabilized.append(row_out)
        return stabilized

    def _solve_cached(self, board: List[List[str]]) -> SolveResult:
        key = tuple("".join(row) for row in board)
        cached = self._solve_cache.get(key)
        if cached is not None:
            return cached
        res = solve_marupeke(board, check_unique=True, timeout_sec=0.6)
        if len(self._solve_cache) >= 64:
            self._solve_cache.clear()
        self._solve_cache[key] = res
        return res

    def _track_quad_optical_flow(
        self,
        frame_gray: np.ndarray,
        prev_quad: np.ndarray,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        if self._prev_gray is None or self._prev_gray.shape != frame_gray.shape:
            return None, None, None

        if self._prev_pts is None or len(self._prev_pts) < 12:
            mask = np.zeros_like(self._prev_gray)
            cv2.fillConvexPoly(mask, prev_quad.astype(np.int32), 255)
            pts = cv2.goodFeaturesToTrack(
                self._prev_gray,
                maxCorners=60,
                qualityLevel=0.05,
                minDistance=10,
                mask=mask,
            )
            if pts is None or len(pts) < 10:
                return None, None, None
            self._prev_pts = pts

        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_gray,
            frame_gray,
            self._prev_pts,
            None,
            winSize=(21, 21),
            maxLevel=3,
        )
        if next_pts is None or status is None:
            return None, None, None

        good_old = self._prev_pts[status.ravel() == 1]
        good_new = next_pts[status.ravel() == 1]
        if len(good_new) < 8:
            return None, None, None

        H, inliers = cv2.findHomography(good_old, good_new, cv2.RANSAC, 4.0)
        if H is None or inliers is None or int(np.sum(inliers)) < 6:
            return None, None, None

        warped = cv2.perspectiveTransform(prev_quad.reshape(1, 4, 2).astype(np.float32), H).reshape(4, 2)
        h, w = frame_gray.shape[:2]
        if not _is_valid_quad(warped, min_area=0.02 * float(h * w)):
            return None, None, None

        self._prev_pts = good_new.reshape(-1, 1, 2)
        return _order_quad_points(warped), good_old.reshape(-1, 2), good_new.reshape(-1, 2)

    def _compute_scan_flow_points(
        self,
        frame_bgr: np.ndarray,
        quad: np.ndarray,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        flow_prev = None
        flow_curr = None

        if (
            self._prev_gray is not None
            and self._prev_gray.shape == gray.shape
            and self._prev_pts is not None
            and len(self._prev_pts) >= 8
        ):
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(
                self._prev_gray, gray, self._prev_pts, None, winSize=(19, 19), maxLevel=3
            )
            if nxt is not None and st is not None:
                good_old = self._prev_pts[st.ravel() == 1]
                good_new = nxt[st.ravel() == 1]
                if len(good_new) >= 6:
                    flow_prev = good_old.reshape(-1, 2)
                    flow_curr = good_new.reshape(-1, 2)

        mask = np.zeros_like(gray)
        cv2.fillConvexPoly(mask, quad.astype(np.int32), 255)
        fresh_pts = cv2.goodFeaturesToTrack(gray, maxCorners=48, qualityLevel=0.05, minDistance=12, mask=mask)
        if flow_curr is None and fresh_pts is not None:
            flow_curr = fresh_pts.reshape(-1, 2)

        self._prev_gray = gray
        self._prev_pts = fresh_pts
        return flow_prev, flow_curr

    def process_worker_frame(self, frame_bgr: np.ndarray) -> None:
        """Ejecuta detección automática o seguimiento AR/Tutor/VR sobre un frame."""
        if frame_bgr is None or frame_bgr.size == 0:
            return

        with self._lock:
            mode = self._mode
            allow_full = self._allow_full_image
            ar_n = self._ar_vision.grid_size if self._ar_vision is not None else None
            ar_vis = self._ar_vision
            prev_ar_quad = self._ar_quad.copy() if self._ar_quad is not None else None
            need_flow = self._axes_flow_overlay or self._inspector_mode

        now = time.monotonic()

        if mode in ("ar", "tutor", "vr_robot") and ar_n is not None:
            det = detect_board_quad_fast(
                frame_bgr,
                grid_size=ar_n,
                allowed_sizes=(ar_n,),
                allow_full_image=allow_full,
                min_grid_score=0.44,
            )
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

            tracked_quad: Optional[np.ndarray] = None
            pts = None
            f_prev: Optional[np.ndarray] = None
            f_curr: Optional[np.ndarray] = None

            if det is not None:
                tracked_quad = det[0]
                if need_flow:
                    f_prev, f_curr = self._compute_scan_flow_points(frame_bgr, tracked_quad)
                    pts = self._prev_pts
                else:
                    mask = np.zeros_like(gray)
                    cv2.fillConvexPoly(mask, tracked_quad.astype(np.int32), 255)
                    pts = cv2.goodFeaturesToTrack(gray, maxCorners=60, qualityLevel=0.05, minDistance=10, mask=mask)
            elif prev_ar_quad is not None:
                cand_quad, g_old, g_new = self._track_quad_optical_flow(gray, prev_ar_quad)
                if cand_quad is not None and verify_board_quad_present(
                    frame_bgr, cand_quad, ar_n, min_grid_score=0.38
                ):
                    tracked_quad = cand_quad
                    pts = self._prev_pts
                    f_prev = g_old
                    f_curr = g_new

            smoothed_quad: Optional[np.ndarray] = None
            missed_count = 0
            telemetry = (
                compute_optical_metrics(ar_vis, tracked_quad, frame_bgr.shape)
                if tracked_quad is not None and ar_vis is not None
                else None
            )

            with self._lock:
                self._prev_gray = gray
                if tracked_quad is not None:
                    smoothed_quad = _smooth_quad(self._ar_quad, tracked_quad, alpha=0.45)
                    self._ar_quad = smoothed_quad
                    self._ar_missed_frames = 0
                    self._flow_prev_pts = f_prev
                    self._flow_curr_pts = f_curr
                    if telemetry is not None:
                        self._latest_telemetry = telemetry
                    if pts is not None:
                        self._prev_pts = pts
                else:
                    self._ar_missed_frames += 1
                    missed_count = self._ar_missed_frames
                    self._prev_pts = None
                    if missed_count > 3:
                        self._flow_prev_pts = None
                        self._flow_curr_pts = None
                        self._latest_telemetry = None

            if mode == "vr_robot":
                if smoothed_quad is not None:
                    fh, fw = frame_bgr.shape[:2]
                    self._vr_engine.update_board_pose(smoothed_quad, fw, fh)
                elif missed_count > 3:
                    self._vr_engine.set_visible(False)
            return

        # Modo escaneo automático (6x6 - 10x10)
        vision = extract_board_from_frame(
            frame_bgr,
            grid_size=None,
            allowed_sizes=CAMERA_GRID_CANDIDATES,
            allow_full_image=allow_full,
            min_grid_score=0.66,
        )

        if vision is None:
            with self._lock:
                self._scan_missed_frames += 1
                if self._scan_missed_frames >= 3 or (now - self._last_detect_ts) > 0.22:
                    self._latest_vision = None
                    self._latest_solve = None
                    self._latest_stabilized_board = None
                    self._latest_violations = []
                    self._display_quad = None
                    self._flow_prev_pts = None
                    self._flow_curr_pts = None
                    self._latest_telemetry = None
                if (now - self._last_detect_ts) > 0.50:
                    self._board_history.clear()
                    self._history_size = None
            return

        with self._lock:
            self._scan_missed_frames = 0
            stabilized_board = self._stabilize_board(vision.board)
            smoothed_quad = _smooth_quad(self._display_quad, vision.board_quad, alpha=0.50)

        try:
            violations = validate_board(stabilized_board)
        except ValueError:
            violations = []

        solve_res = self._solve_cached(stabilized_board)
        telemetry = compute_optical_metrics(vision, smoothed_quad, frame_bgr.shape)
        f_prev, f_curr = self._compute_scan_flow_points(frame_bgr, smoothed_quad) if need_flow else (None, None)

        with self._lock:
            self._latest_vision = vision
            self._latest_stabilized_board = stabilized_board
            self._latest_violations = violations
            self._latest_solve = solve_res
            self._display_quad = smoothed_quad
            self._latest_telemetry = telemetry
            self._flow_prev_pts = f_prev
            self._flow_curr_pts = f_curr
            self._last_detect_ts = now
            if solve_res.solved and solve_res.solution is not None:
                self._valid_vision = vision
                self._valid_solve = solve_res
                self._valid_board = [row[:] for row in stabilized_board]
                self._valid_ts = now

    def _get_active_solvable_locked(self) -> Optional[Tuple[VisionResult, List[List[str]], SolveResult]]:
        if (
            self._ar_vision is not None
            and self._ar_initial_board is not None
            and self._ar_solve is not None
            and self._ar_solve.solved
            and self._ar_solve.solution is not None
        ):
            return self._ar_vision, self._ar_initial_board, self._ar_solve

        if (
            self._latest_vision is not None
            and self._latest_stabilized_board is not None
            and self._latest_solve is not None
            and self._latest_solve.solved
            and self._latest_solve.solution is not None
        ):
            return self._latest_vision, self._latest_stabilized_board, self._latest_solve

        if (
            self._valid_vision is not None
            and self._valid_board is not None
            and self._valid_solve is not None
            and (time.monotonic() - self._valid_ts) <= self._grace_seconds
        ):
            return self._valid_vision, self._valid_board, self._valid_solve
        return None

    def _lock_board_for_mode_locked(self) -> Tuple[Optional[Tuple[VisionResult, List[List[str]], SolveResult]], Optional[str]]:
        candidate = self._get_active_solvable_locked()
        if candidate is None:
            if self._latest_vision is not None and self._latest_solve is not None:
                err = self._latest_solve.error or "No se pudo resolver el tablero leído."
                return None, f"Tablero {self._latest_vision.grid_size}x{self._latest_vision.grid_size} incompleto o con error de lectura: {err}"
            return None, "No hay ningún tablero Marupeke válido detectado en cámara."

        vision, board, _ = candidate
        self._ar_vision = vision
        self._ar_initial_board = [row[:] for row in board]
        if self._ar_quad is None:
            self._ar_quad = self._display_quad.copy() if self._display_quad is not None else vision.board_quad.copy()
        self._ar_missed_frames = 0
        self._prev_gray = None
        self._prev_pts = None
        return candidate, None

    def activate_ar_solution(self) -> Tuple[bool, str]:
        """Resuelve el tablero detectado actual y activa la superposición AR."""
        with self._lock:
            if self._mode == "ar" and self._ar_vision is not None and self._ar_solve is not None:
                n = self._ar_vision.grid_size
                return True, f"Realidad Aumentada activa sobre tablero {n}x{n}."

            candidate, err_msg = self._lock_board_for_mode_locked()
            if candidate is None:
                return False, err_msg or "Sin tablero válido."

            vision, _, solve_res = candidate
            self._mode = "ar"
            self._ar_solve = solve_res
            n = vision.grid_size
            num_moves = len(solve_res.move_order)

        self._vr_engine.stop()
        return True, f"Solución {n}x{n} activada en Realidad Aumentada ({num_moves} celdas)."

    def activate_tutor_mode(self) -> Tuple[bool, str]:
        """Activa el modo Tutor Paso a Paso (Pistas AR) sobre el tablero detectado."""
        with self._lock:
            if self._mode == "tutor" and self._ar_vision is not None and self._ar_solve is not None:
                n = self._ar_vision.grid_size
                return True, f"Tutor AR activo en tablero {n}x{n} (paso {self._tutor_step + 1}/{len(self._ar_solve.move_order)})."

            candidate, err_msg = self._lock_board_for_mode_locked()
            if candidate is None:
                return False, err_msg or "Sin tablero válido."

            vision, board, solve_res = candidate
            self._mode = "tutor"
            self._ar_solve = solve_res
            self._tutor_step = 0
            self._tutor_explanations = build_move_explanations(board, solve_res.move_order)
            n = vision.grid_size
            total = len(solve_res.move_order)

        self._vr_engine.stop()
        return True, f"Tutor AR {n}x{n} iniciado ({total} pasos lógicos)."

    def activate_vr_robot(self, speed: float = 2.0) -> Tuple[bool, str]:
        """Activa el modo Robot en Realidad Virtual superpuesto en el frame de cámara."""
        with self._lock:
            if self._mode == "vr_robot" and self._ar_vision is not None and self._ar_solve is not None:
                n = self._ar_vision.grid_size
                self._vr_engine.set_speed(speed)
                return True, f"Robot VR ya activo sobre tablero {n}x{n}."

            candidate, err_msg = self._lock_board_for_mode_locked()
            if candidate is None:
                return False, err_msg or "Sin tablero válido."

            vision, _, solve_res = candidate
            self._mode = "vr_robot"
            self._ar_solve = solve_res
            quad_init = self._ar_quad.copy()  # type: ignore[union-attr]
            fh, fw = vision.original_image.shape[:2]
            n = vision.grid_size
            num_moves = len(solve_res.move_order)

        self._vr_engine.start_session(solve_res, speed=speed)
        self._vr_engine.update_board_pose(quad_init, fw, fh)
        return True, f"Robot VR {n}x{n} activado en realidad virtual ({num_moves} movimientos)."

    def get_solve_result_for_robot(self) -> Tuple[Optional[SolveResult], str]:
        """Obtiene el SolveResult listo para enviar al simulador PyBullet independiente."""
        with self._lock:
            candidate = self._get_active_solvable_locked()
            if candidate is None:
                if self._latest_vision is not None and self._latest_solve is not None:
                    err = self._latest_solve.error or "Lectura inválida."
                    return None, f"No se puede lanzar el simulador: {err}"
                return None, "Apunta la cámara a un tablero Marupeke válido antes de lanzar el simulador."

            vision, _, solve_res = candidate
            n = vision.grid_size
            return solve_res, f"Simulador PyBullet lanzado para tablero {n}x{n}."

    def render_display_frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        """
        Renderiza el frame de cámara. Si NO hay tablero detectado actualmente en escena
        (salvo que el Inspector CV esté abierto explícitamente), devuelve el frame limpio
        sin dibujar absolutamente nada.
        """
        with self._lock:
            mode = self._mode
            inspector_on = self._inspector_mode
            axes_on = self._axes_flow_overlay
            ar_vision = self._ar_vision
            ar_solve = self._ar_solve
            ar_init = self._ar_initial_board
            ar_quad = self._ar_quad.copy() if self._ar_quad is not None else None
            ar_missed = self._ar_missed_frames
            tutor_step = self._tutor_step
            tutor_exps = list(self._tutor_explanations)

            disp_quad = self._display_quad.copy() if self._display_quad is not None else None
            latest_vision = self._latest_vision
            latest_solve = self._latest_solve
            latest_violations = list(self._latest_violations)

            flow_prev = self._flow_prev_pts.copy() if self._flow_prev_pts is not None else None
            flow_curr = self._flow_curr_pts.copy() if self._flow_curr_pts is not None else None
            telemetry = self._latest_telemetry

        if inspector_on:
            if mode in ("ar", "tutor", "vr_robot"):
                vis_use = ar_vision if (ar_quad is not None and ar_missed <= 3) else None
                quad_use = ar_quad if (ar_quad is not None and ar_missed <= 3) else None
            else:
                vis_use = latest_vision if disp_quad is not None else None
                quad_use = disp_quad if latest_vision is not None else None
            return render_cv_inspector_mosaic(
                frame_bgr,
                vision=vis_use,
                board_quad=quad_use,
                flow_prev=flow_prev,
                flow_curr=flow_curr,
                telemetry=telemetry if quad_use is not None else None,
            )

        if mode == "ar":
            if (
                ar_vision is not None
                and ar_solve is not None
                and ar_solve.solution is not None
                and ar_init is not None
                and ar_quad is not None
                and ar_missed <= 3
            ):
                out = render_ar_solution_overlay(
                    frame_bgr,
                    board_quad=ar_quad,
                    initial_board=ar_init,
                    solution_board=ar_solve.solution,
                    x_lines=ar_vision.x_lines,
                    y_lines=ar_vision.y_lines,
                    warp_size=ar_vision.warped_bgr.shape[0],
                    show_grid=True,
                )
                if axes_on:
                    out = draw_3d_axes_and_flow(out, ar_quad, flow_prev=flow_prev, flow_curr=flow_curr)
                return out
            return frame_bgr.copy()

        if mode == "tutor":
            if (
                ar_vision is not None
                and ar_solve is not None
                and ar_init is not None
                and ar_quad is not None
                and ar_missed <= 3
            ):
                out = render_tutor_step_overlay(
                    frame_bgr,
                    board_quad=ar_quad,
                    initial_board=ar_init,
                    move_order=ar_solve.move_order,
                    explanations=tutor_exps,
                    step_idx=tutor_step,
                    x_lines=ar_vision.x_lines,
                    y_lines=ar_vision.y_lines,
                    warp_size=ar_vision.warped_bgr.shape[0],
                )
                if axes_on:
                    out = draw_3d_axes_and_flow(out, ar_quad, flow_prev=flow_prev, flow_curr=flow_curr)
                return out
            return frame_bgr.copy()

        if mode == "vr_robot":
            if (
                ar_vision is not None
                and ar_solve is not None
                and ar_solve.solution is not None
                and ar_init is not None
                and ar_quad is not None
                and ar_missed <= 3
            ):
                out = self._vr_engine.composite_onto_frame(
                    frame_bgr,
                    board_quad=ar_quad,
                    x_lines=ar_vision.x_lines,
                    y_lines=ar_vision.y_lines,
                    warp_size=ar_vision.warped_bgr.shape[0],
                )
                if axes_on:
                    out = draw_3d_axes_and_flow(out, ar_quad, flow_prev=flow_prev, flow_curr=flow_curr)
                return out
            return frame_bgr.copy()

        # Modo scan: solo dibujar si hay detección activa
        out = frame_bgr.copy()
        if disp_quad is not None and latest_vision is not None:
            n = latest_vision.grid_size
            if latest_violations:
                out = draw_violation_overlay(
                    out,
                    disp_quad,
                    latest_violations,
                    n,
                    x_lines=latest_vision.x_lines,
                    y_lines=latest_vision.y_lines,
                    warp_size=latest_vision.warped_bgr.shape[0],
                )
            else:
                is_ok = latest_solve is not None and latest_solve.solved
                color = (129, 185, 16) if is_ok else (11, 158, 245)
                label = f"Tablero {n}x{n} listo" if is_ok else f"Leyendo {n}x{n}..."
                draw_ar_quad_frame(out, disp_quad, color=color, label=label, bg_color=(16, 22, 34))
            if axes_on:
                out = draw_3d_axes_and_flow(out, disp_quad, flow_prev=flow_prev, flow_curr=flow_curr)

        return out

    def get_snapshot(self) -> ControllerSnapshot:
        """Devuelve un resumen del estado actual para actualizar la interfaz Tkinter."""
        vr_prog = self._vr_engine.get_progress()
        with self._lock:
            mode = self._mode
            telemetry = self._latest_telemetry

            if mode in ("ar", "tutor", "vr_robot") and self._ar_vision is not None and self._ar_init_ok():
                n = self._ar_vision.grid_size
                visible = self._ar_quad is not None and self._ar_missed_frames <= 3
                total_moves = len(self._ar_solve.move_order)  # type: ignore[union-attr]
                t_step = self._tutor_step
                t_reason = ""
                t_target: Optional[Tuple[int, int]] = None
                if mode == "tutor":
                    if t_step < total_moves:
                        mr, mc, _ = self._ar_solve.move_order[t_step]  # type: ignore[union-attr]
                        t_target = (mr, mc)
                        if t_step < len(self._tutor_explanations):
                            t_reason = self._tutor_explanations[t_step].reason
                    else:
                        t_reason = f"Tablero {n}x{n} completado."

                if not visible:
                    mode_txt = {"ar": "AR", "tutor": "Tutor AR", "vr_robot": "Robot VR"}[mode]
                    return ControllerSnapshot(
                        active_mode=mode,
                        grid_size=n,
                        board_preview=None,
                        solution_preview=None,
                        solvable=True,
                        has_detection=False,
                        status_text=f"Enfoca el tablero {n}x{n} para continuar ({mode_txt}).",
                        status_kind="idle",
                        vr_progress=vr_prog if mode == "vr_robot" else None,
                        telemetry=None,
                        tutor_step=t_step,
                        tutor_total=total_moves,
                        tutor_reason=t_reason,
                        tutor_target_cell=t_target,
                    )

                if mode == "vr_robot":
                    st_txt = (
                        f"Robot VR {n}x{n}: tablero resuelto en realidad virtual."
                        if vr_prog.completed
                        else f"Robot VR {n}x{n}: colocando pieza {vr_prog.placed}/{vr_prog.total}..."
                    )
                    st_kind = "vr"
                elif mode == "tutor":
                    st_txt = (
                        f"Tutor AR {n}x{n}: todas las pistas completadas."
                        if t_step >= total_moves
                        else f"Tutor AR {n}x{n}: paso {t_step + 1}/{total_moves}."
                    )
                    st_kind = "tutor"
                else:
                    st_txt = f"AR activa: tablero {n}x{n} resuelto sobre la cámara."
                    st_kind = "ar"

                # En Tutor, en la vista previa mostramos los pasos revelados hasta ahora
                if mode == "tutor":
                    preview_sol = [row[:] for row in self._ar_initial_board]  # type: ignore[union-attr]
                    for k in range(min(t_step, total_moves)):
                        kr, kc, ksym = self._ar_solve.move_order[k]  # type: ignore[union-attr]
                        preview_sol[kr][kc] = ksym
                else:
                    preview_sol = [row[:] for row in self._ar_solve.solution]  # type: ignore[union-attr]

                return ControllerSnapshot(
                    active_mode=mode,
                    grid_size=n,
                    board_preview=[row[:] for row in self._ar_initial_board],  # type: ignore[union-attr]
                    solution_preview=preview_sol,
                    solvable=True,
                    has_detection=True,
                    status_text=st_txt,
                    status_kind=st_kind,
                    vr_progress=vr_prog if mode == "vr_robot" else None,
                    telemetry=telemetry,
                    tutor_step=t_step,
                    tutor_total=total_moves,
                    tutor_reason=t_reason,
                    tutor_target_cell=t_target,
                )

            if self._latest_vision is not None and self._latest_stabilized_board is not None:
                n = self._latest_vision.grid_size
                if self._latest_violations:
                    return ControllerSnapshot(
                        active_mode="scan",
                        grid_size=n,
                        board_preview=[row[:] for row in self._latest_stabilized_board],
                        solution_preview=None,
                        solvable=False,
                        has_detection=True,
                        status_text=f"Error detectado en {n}x{n}: 3 símbolos iguales seguidos.",
                        status_kind="error",
                        telemetry=telemetry,
                        has_violation=True,
                    )

                is_ok = self._latest_solve is not None and self._latest_solve.solved and self._latest_solve.solution is not None
                if is_ok:
                    return ControllerSnapshot(
                        active_mode="scan",
                        grid_size=n,
                        board_preview=[row[:] for row in self._latest_stabilized_board],
                        solution_preview=[row[:] for row in self._latest_solve.solution],  # type: ignore[union-attr]
                        solvable=True,
                        has_detection=True,
                        status_text=f"Tablero {n}x{n} detectado automáticamente. Elige un modo.",
                        status_kind="detected",
                        telemetry=telemetry,
                    )
                return ControllerSnapshot(
                    active_mode="scan",
                    grid_size=n,
                    board_preview=[row[:] for row in self._latest_stabilized_board],
                    solution_preview=None,
                    solvable=False,
                    has_detection=True,
                    status_text=f"Tablero {n}x{n} detectado; mejora ángulo o luz para lectura limpia.",
                    status_kind="warn",
                    telemetry=telemetry,
                )

            return ControllerSnapshot(
                active_mode="scan",
                grid_size=None,
                board_preview=None,
                solution_preview=None,
                solvable=False,
                has_detection=False,
                status_text="Buscando tablero Marupeke (detección automática)...",
                status_kind="idle",
                telemetry=None,
            )

    def _ar_init_ok(self) -> bool:
        return self._ar_initial_board is not None and self._ar_solve is not None and self._ar_solve.solution is not None


class ModernButton(tk.Canvas):
    """Botón redondeado moderno con hover suave, icono geométrico y badge de estado activo."""

    def __init__(
        self,
        parent: tk.Widget,
        text: str,
        icon: str,
        accent: str,
        command: Callable[[], None],
        font_main: Tuple[str, int, str],
        font_badge: Tuple[str, int, str],
        height: int = 38,
        base_bg: str = BG_CARD_ALT,
    ) -> None:
        super().__init__(
            parent,
            width=10,
            height=height,
            bg=parent.cget("bg"),
            highlightthickness=0,
            bd=0,
            cursor="hand2",
        )
        self._text = text
        self._icon = icon
        self._accent = accent
        self._base_bg = base_bg
        self._command = command
        self._font_main = font_main
        self._font_badge = font_badge
        self._hovered = False
        self._pressed = False
        self._active = False
        self._disabled = False

        self.bind("<Configure>", lambda _e: self._redraw())
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<ButtonRelease-1>", self._on_release)

    def set_state(self, active: bool = False, disabled: bool = False) -> None:
        if active != self._active or disabled != self._disabled:
            self._active = active
            self._disabled = disabled
            self.configure(cursor="arrow" if disabled else "hand2")
            self._redraw()

    def _on_enter(self, _e: Any) -> None:
        self._hovered = True
        self._redraw()

    def _on_leave(self, _e: Any) -> None:
        self._hovered = False
        self._pressed = False
        self._redraw()

    def _on_press(self, _e: Any) -> None:
        if not self._disabled:
            self._pressed = True
            self._redraw()

    def _on_release(self, event: Any) -> None:
        was_pressed = self._pressed
        self._pressed = False
        self._redraw()
        if was_pressed and not self._disabled:
            w = self.winfo_width()
            h = self.winfo_height()
            if 0 <= event.x <= w and 0 <= event.y <= h:
                self._command()

    def _redraw(self) -> None:
        self.delete("all")
        w = max(60, self.winfo_width())
        h = max(28, self.winfo_height())

        if self._disabled:
            fill = _hex_blend(BG_CARD, self._base_bg, 0.45)
            border = BORDER_SUBTLE
            fg = TEXT_MUTED
            icon_fg = TEXT_MUTED
        elif self._active:
            fill = _hex_blend(self._base_bg, self._accent, 0.28 if self._hovered else 0.22)
            border = self._accent
            fg = TEXT_PRIMARY
            icon_fg = self._accent
        elif self._pressed:
            fill = _hex_blend(self._base_bg, self._accent, 0.22)
            border = self._accent
            fg = TEXT_PRIMARY
            icon_fg = self._accent
        elif self._hovered:
            fill = _hex_blend(self._base_bg, self._accent, 0.14)
            border = _hex_blend(BORDER_MUTED, self._accent, 0.65)
            fg = TEXT_PRIMARY
            icon_fg = self._accent
        else:
            fill = self._base_bg
            border = BORDER_MUTED
            fg = TEXT_PRIMARY
            icon_fg = self._accent

        pts = _rounded_rect_points(1.5, 1.5, w - 1.5, h - 1.5, 10.0)
        self.create_polygon(pts, smooth=True, fill=fill, outline=border, width=1.6 if self._active else 1.2)
        self.create_rectangle(3.5, 8, 6.5, h - 8, fill=icon_fg, outline="")

        cy = h * 0.5
        self._draw_vector_icon(21.0, cy, icon_fg)
        self.create_text(36, cy, text=self._text, fill=fg, font=self._font_main, anchor="w")

        if self._active:
            bw, bh = 50, 17
            bx1, by0 = w - 9, cy - bh * 0.5
            bx0, by1 = bx1 - bw, cy + bh * 0.5
            bpts = _rounded_rect_points(bx0, by0, bx1, by1, 8.0)
            self.create_polygon(bpts, smooth=True, fill=self._accent, outline="")
            self.create_text((bx0 + bx1) * 0.5, cy, text="ACTIVO", fill=BG_MAIN, font=self._font_badge, anchor="center")

    def _draw_vector_icon(self, cx: float, cy: float, color: str) -> None:
        kind = self._icon
        if kind in ("diamond", "◈"):
            self.create_polygon(cx, cy - 6, cx + 6, cy, cx, cy + 6, cx - 6, cy, fill="", outline=color, width=1.8)
            self.create_oval(cx - 1.8, cy - 1.8, cx + 1.8, cy + 1.8, fill=color, outline="")
        elif kind in ("star", "✦"):
            self.create_polygon(
                cx, cy - 6.5, cx + 2, cy - 2, cx + 6.5, cy, cx + 2, cy + 2,
                cx, cy + 6.5, cx - 2, cy + 2, cx - 6.5, cy, cx - 2, cy - 2,
                fill=color, outline="",
            )
        elif kind in ("target", "◎"):
            self.create_oval(cx - 6, cy - 6, cx + 6, cy + 6, outline=color, width=1.6)
            self.create_oval(cx - 2.5, cy - 2.5, cx + 2.5, cy + 2.5, fill=color, outline="")
        elif kind in ("play", "▶"):
            self.create_polygon(cx - 4, cy - 5.5, cx + 6, cy, cx - 4, cy + 5.5, fill=color, outline="")
        elif kind in ("refresh", "↻"):
            self.create_arc(cx - 5.5, cy - 5.5, cx + 5.5, cy + 5.5, start=35, extent=285, style=tk.ARC, outline=color, width=1.8)
            self.create_polygon(cx + 2, cy - 6.5, cx + 6.5, cy - 4.5, cx + 3.5, cy - 1, fill=color, outline="")
        elif kind in ("grid", "▦"):
            for dx in (-4.5, 1.0):
                for dy in (-4.5, 1.0):
                    self.create_rectangle(cx + dx, cy + dy, cx + dx + 3.5, cy + dy + 3.5, fill=color, outline="")
        elif kind in ("camera", "●"):
            self.create_oval(cx - 5.5, cy - 5.5, cx + 5.5, cy + 5.5, outline=color, width=1.6)
            self.create_oval(cx - 2.2, cy - 2.2, cx + 2.2, cy + 2.2, fill=color, outline="")
        else:
            self.create_oval(cx - 4, cy - 4, cx + 4, cy + 4, fill=color, outline="")


class SpeedSelector(tk.Frame):
    """Control segmentado moderno para seleccionar velocidad de animación/simulación."""

    def __init__(
        self,
        parent: tk.Widget,
        options: List[str],
        initial: str,
        font_btn: Tuple[str, int, str],
        on_change: Callable[[float], None],
    ) -> None:
        super().__init__(parent, bg=BG_VIEWPORT, padx=3, pady=3, highlightthickness=1, highlightbackground=BORDER_MUTED)
        self._speed_options = options
        self._value = initial
        self._on_change = on_change
        self._buttons: Dict[str, tk.Label] = {}

        for opt in options:
            lbl = tk.Label(
                self,
                text=opt,
                font=font_btn,
                padx=9,
                pady=3,
                cursor="hand2",
            )
            lbl.pack(side=tk.LEFT, padx=1)
            lbl.bind("<Button-1>", lambda _e, o=opt: self._select(o))
            self._buttons[opt] = lbl

        self._refresh_styles()

    def get_speed_float(self) -> float:
        return float(self._value.rstrip("x"))

    def get_speed_str(self) -> str:
        return self._value.rstrip("x")

    def _select(self, opt: str) -> None:
        if opt != self._value:
            self._value = opt
            self._refresh_styles()
            self._on_change(self.get_speed_float())

    def _refresh_styles(self) -> None:
        for opt, lbl in self._buttons.items():
            if opt == self._value:
                lbl.configure(bg=ACCENT_VIOLET, fg=TEXT_PRIMARY)
            else:
                lbl.configure(bg=BG_VIEWPORT, fg=TEXT_SECONDARY)


class MarupekeCameraApp:
    """Interfaz gráfica moderna Tkinter con cámara en vivo, AR, Tutor, Robot VR, PyBullet e Inspector CV."""

    def __init__(
        self,
        camera_index: int = 0,
        image_path: Optional[Path] = None,
        width: int = 1280,
        height: int = 720,
    ) -> None:
        self.camera_index = camera_index
        self.req_width = width
        self.req_height = height
        self.controller = BoardTrackerController()

        self._running = True
        self._frame_lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._last_rendered_bgr: Optional[np.ndarray] = None
        self._static_image: Optional[np.ndarray] = None
        self._source_label_text: str = "Cámara en vivo"

        self._cap: Optional[cv2.VideoCapture] = None
        self._robot_proc: Optional[subprocess.Popen] = None
        self._temp_files: List[Path] = []
        self._photo_ref: Optional[ImageTk.PhotoImage] = None
        self._override_status: Optional[Tuple[str, str, float]] = None

        self.root = tk.Tk()
        self.root.title("Marupeke Vision Studio — Visión Clásica • AR • Tutor • Robot VR")
        self.root.configure(bg=BG_MAIN)
        self.root.geometry("1280x760")
        self.root.minsize(1040, 690)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self._font_family = self._pick_font_family()
        self._build_ui()
        self._bind_shortcuts()

        if image_path is not None:
            self._load_static_image(image_path)
        else:
            self._open_camera()

        self._capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._vision_thread = threading.Thread(target=self._vision_loop, daemon=True)
        self._capture_thread.start()
        self._vision_thread.start()

        self.root.after(30, self._ui_tick)

    def _pick_font_family(self) -> str:
        try:
            avail = set(tkfont.families(self.root))
            for fam in ("Inter", "Segoe UI", "Ubuntu", "Cantarell", "DejaVu Sans"):
                if fam in avail:
                    return fam
        except Exception:
            pass
        return "Sans"

    def _f(self, size: int, weight: str = "normal") -> Tuple[str, int, str]:
        return (self._font_family, size, weight)

    def _make_card(self, parent: tk.Widget, pady_bottom: int = 8) -> tk.Frame:
        card = tk.Frame(
            parent,
            bg=BG_CARD,
            highlightthickness=1,
            highlightbackground=BORDER_SUBTLE,
            padx=12,
            pady=10,
        )
        card.pack(fill=tk.X, pady=(0, pady_bottom))
        return card

    def _make_tool_pill(self, parent: tk.Widget, text: str, command: Callable[[], None]) -> tk.Label:
        lbl = tk.Label(
            parent,
            text=text,
            bg=BG_CARD_ALT,
            fg=TEXT_SECONDARY,
            font=self._f(8, "bold"),
            padx=9,
            pady=4,
            cursor="hand2",
            highlightthickness=1,
            highlightbackground=BORDER_MUTED,
        )
        lbl.pack(side=tk.LEFT, padx=(6, 0))
        lbl.bind("<Button-1>", lambda _e: command())
        return lbl

    def _build_ui(self) -> None:
        # 1. Barra superior (Header)
        header = tk.Frame(
            self.root,
            bg=BG_CARD,
            height=56,
            highlightthickness=1,
            highlightbackground=BORDER_SUBTLE,
            padx=16,
            pady=8,
        )
        header.pack(fill=tk.X, padx=14, pady=(10, 8))
        header.pack_propagate(False)

        brand_left = tk.Frame(header, bg=BG_CARD)
        brand_left.pack(side=tk.LEFT, fill=tk.Y)

        logo = tk.Canvas(brand_left, width=36, height=36, bg=BG_CARD, highlightthickness=0)
        logo.pack(side=tk.LEFT, padx=(0, 12))
        logo.create_polygon(_rounded_rect_points(1, 1, 35, 35, 9), smooth=True, fill=BG_CARD_ALT, outline=BORDER_MUTED, width=1.2)
        logo.create_rectangle(6, 6, 16, 16, fill="#1f293d", outline=ACCENT_EMERALD, width=1.2)
        logo.create_oval(20, 7, 29, 16, outline=ACCENT_BLUE, width=2.2)
        logo.create_line(7, 21, 15, 29, fill=ACCENT_RED, width=2.2)
        logo.create_line(15, 21, 7, 29, fill=ACCENT_RED, width=2.2)
        logo.create_rectangle(20, 20, 29, 29, fill=ACCENT_VIOLET, outline="")

        titles = tk.Frame(brand_left, bg=BG_CARD)
        titles.pack(side=tk.LEFT)
        tk.Label(titles, text="Marupeke Vision Studio", bg=BG_CARD, fg=TEXT_PRIMARY, font=self._f(13, "bold")).pack(anchor="w")
        tk.Label(
            titles,
            text="Visión Clásica 6x6–10x10  •  AR  •  Tutor  •  Robot VR  •  PyBullet",
            bg=BG_CARD,
            fg=TEXT_SECONDARY,
            font=self._f(9),
        ).pack(anchor="w")

        # Pastillas de telemetría y estado a la derecha del header (sin selector manual)
        pills = tk.Frame(header, bg=BG_CARD)
        pills.pack(side=tk.RIGHT)

        self.telemetry_pill_var = tk.StringVar(value="")
        self.telemetry_pill = tk.Label(
            pills,
            textvariable=self.telemetry_pill_var,
            bg=BG_CARD_ALT,
            fg=ACCENT_CYAN,
            font=self._f(8, "bold"),
            padx=10,
            pady=5,
            highlightthickness=1,
            highlightbackground=BORDER_MUTED,
        )

        self.auto_pill = tk.Label(
            pills,
            text="AUTO  6x6–10x10",
            bg=BG_CARD_ALT,
            fg=TEXT_SECONDARY,
            font=self._f(8, "bold"),
            padx=10,
            pady=5,
            highlightthickness=1,
            highlightbackground=BORDER_MUTED,
        )
        self.auto_pill.pack(side=tk.LEFT, padx=(0, 8))

        self.header_status_frame = tk.Frame(
            pills,
            bg=BG_CARD_ALT,
            padx=10,
            pady=4,
            highlightthickness=1,
            highlightbackground=BORDER_MUTED,
        )
        self.header_status_frame.pack(side=tk.LEFT)
        self.header_dot_canvas = tk.Canvas(self.header_status_frame, width=10, height=10, bg=BG_CARD_ALT, highlightthickness=0)
        self.header_dot_canvas.pack(side=tk.LEFT, padx=(0, 6))
        self.header_dot_oval = self.header_dot_canvas.create_oval(1, 1, 9, 9, fill=TEXT_MUTED, outline="")
        self.header_pill_var = tk.StringVar(value="ESPERANDO TABLERO")
        self.header_pill_lbl = tk.Label(
            self.header_status_frame,
            textvariable=self.header_pill_var,
            bg=BG_CARD_ALT,
            fg=TEXT_PRIMARY,
            font=self._f(8, "bold"),
        )
        self.header_pill_lbl.pack(side=tk.LEFT)

        # 2. Contenedor principal
        main = tk.Frame(self.root, bg=BG_MAIN)
        main.pack(fill=tk.BOTH, expand=True, padx=14, pady=(0, 12))

        # Panel izquierdo: empaquetar barras inferiores primero para que el vídeo nunca las oculte
        left_col = tk.Frame(main, bg=BG_MAIN)
        left_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 12))

        # Barra inferior de telemetría + toggles de visión clásica
        telemetry = tk.Frame(
            left_col,
            bg=BG_CARD,
            height=42,
            highlightthickness=1,
            highlightbackground=BORDER_SUBTLE,
            padx=12,
        )
        telemetry.pack(side=tk.BOTTOM, fill=tk.X, pady=(8, 0))
        telemetry.pack_propagate(False)

        self.source_var = tk.StringVar(value="Fuente: Cámara en vivo")
        tk.Label(telemetry, textvariable=self.source_var, bg=BG_CARD, fg=TEXT_SECONDARY, font=self._f(8, "bold")).pack(side=tk.LEFT)

        self.opt_metrics_var = tk.StringVar(value="")
        tk.Label(telemetry, textvariable=self.opt_metrics_var, bg=BG_CARD, fg=TEXT_MUTED, font=self._f(8)).pack(side=tk.LEFT, padx=(12, 0))

        tools_right = tk.Frame(telemetry, bg=BG_CARD)
        tools_right.pack(side=tk.RIGHT)
        self.pill_inspector = self._make_tool_pill(tools_right, "Inspector CV", self._on_toggle_inspector)
        self.pill_axes = self._make_tool_pill(tools_right, "Ejes 3D", self._on_toggle_axes_flow)
        self.pill_capture = self._make_tool_pill(tools_right, "Capturar", self._on_capture_snapshot)

        # Contenedor reservado para franja contextual (Tutor o Robot VR)
        self.context_holder = tk.Frame(left_col, bg=BG_MAIN)
        self.context_holder.pack(side=tk.BOTTOM, fill=tk.X)

        self.context_bar = tk.Frame(
            self.context_holder,
            bg=BG_CARD_ALT,
            height=38,
            highlightthickness=1,
            highlightbackground=BORDER_MUTED,
            padx=12,
        )
        self.context_bar.pack_propagate(False)

        # Sub-widgets para Tutor AR
        self.tutor_ctx_frame = tk.Frame(self.context_bar, bg=BG_CARD_ALT)
        self.btn_tutor_prev = tk.Label(
            self.tutor_ctx_frame,
            text="< Ant",
            bg=BG_VIEWPORT,
            fg=TEXT_PRIMARY,
            font=self._f(8, "bold"),
            padx=9,
            pady=3,
            cursor="hand2",
            highlightthickness=1,
            highlightbackground=ACCENT_AMBER,
        )
        self.btn_tutor_prev.pack(side=tk.LEFT, padx=(0, 6))
        self.btn_tutor_prev.bind("<Button-1>", lambda _e: self._on_tutor_prev())

        self.btn_tutor_next = tk.Label(
            self.tutor_ctx_frame,
            text="Sig >",
            bg=ACCENT_AMBER,
            fg=BG_MAIN,
            font=self._f(8, "bold"),
            padx=9,
            pady=3,
            cursor="hand2",
        )
        self.btn_tutor_next.pack(side=tk.LEFT, padx=(0, 10))
        self.btn_tutor_next.bind("<Button-1>", lambda _e: self._on_tutor_next())

        self.tutor_reason_var = tk.StringVar(value="")
        tk.Label(
            self.tutor_ctx_frame,
            textvariable=self.tutor_reason_var,
            bg=BG_CARD_ALT,
            fg=TEXT_PRIMARY,
            font=self._f(9, "bold"),
        ).pack(side=tk.LEFT, fill=tk.X, expand=True)

        # Sub-widgets para Robot VR
        self.vr_ctx_frame = tk.Frame(self.context_bar, bg=BG_CARD_ALT)
        self.vr_prog_var = tk.StringVar(value="")
        tk.Label(self.vr_ctx_frame, textvariable=self.vr_prog_var, bg=BG_CARD_ALT, fg=ACCENT_VIOLET, font=self._f(9, "bold")).pack(side=tk.LEFT, padx=(0, 10))
        self.vr_prog_canvas = tk.Canvas(self.vr_ctx_frame, width=180, height=10, bg=BG_VIEWPORT, highlightthickness=1, highlightbackground=BORDER_MUTED)
        self.vr_prog_canvas.pack(side=tk.LEFT, padx=(0, 12))
        self.btn_vr_replay = tk.Label(
            self.vr_ctx_frame,
            text="Repetir",
            bg=BG_VIEWPORT,
            fg=TEXT_PRIMARY,
            font=self._f(8, "bold"),
            padx=9,
            pady=3,
            cursor="hand2",
            highlightthickness=1,
            highlightbackground=ACCENT_VIOLET,
        )
        self.btn_vr_replay.pack(side=tk.RIGHT)
        self.btn_vr_replay.bind("<Button-1>", lambda _e: self._on_restart_vr())

        # Viewport de cámara (al final para ocupar exactamente el espacio restante)
        self.viewport_card = tk.Frame(
            left_col,
            bg=BG_VIEWPORT,
            highlightthickness=2,
            highlightbackground=BORDER_SUBTLE,
        )
        self.viewport_card.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.viewport_card.pack_propagate(False)

        self.video_label = tk.Label(
            self.viewport_card,
            bg=BG_VIEWPORT,
            text="Iniciando cámara...",
            fg=TEXT_SECONDARY,
            font=self._f(12),
        )
        self.video_label.pack(fill=tk.BOTH, expand=True, padx=2, pady=2)

        # Panel derecho: Sidebar de 3 tarjetas
        sidebar = tk.Frame(main, bg=BG_MAIN, width=356)
        sidebar.pack(side=tk.RIGHT, fill=tk.Y)
        sidebar.pack_propagate(False)

        # Tarjeta 1: Estado y Vista Previa 2D
        card1 = self._make_card(sidebar, pady_bottom=8)
        tk.Label(card1, text="DETECCIÓN EN VIVO", bg=BG_CARD, fg=TEXT_MUTED, font=self._f(8, "bold")).pack(anchor="w", pady=(0, 5))

        status_box = tk.Frame(card1, bg=BG_VIEWPORT, highlightthickness=1, highlightbackground=BORDER_SUBTLE)
        status_box.pack(fill=tk.X, pady=(0, 8))
        self.status_stripe = tk.Frame(status_box, bg=TEXT_MUTED, width=4)
        self.status_stripe.pack(side=tk.LEFT, fill=tk.Y)

        self.status_var = tk.StringVar(value="Iniciando...")
        self.status_label = tk.Label(
            status_box,
            textvariable=self.status_var,
            bg=BG_VIEWPORT,
            fg=TEXT_PRIMARY,
            font=self._f(8, "bold"),
            wraplength=300,
            justify=tk.LEFT,
            padx=10,
            pady=7,
        )
        self.status_label.pack(side=tk.LEFT, fill=tk.X, expand=True)

        preview_wrap = tk.Frame(card1, bg=BG_CARD)
        preview_wrap.pack(fill=tk.X)
        self.preview_canvas = tk.Canvas(
            preview_wrap,
            width=168,
            height=168,
            bg=BG_VIEWPORT,
            highlightthickness=1,
            highlightbackground=BORDER_MUTED,
        )
        self.preview_canvas.pack()

        # Tarjeta 2: Modos de Resolución
        card2 = self._make_card(sidebar, pady_bottom=8)
        tk.Label(card2, text="MODOS DE RESOLUCIÓN", bg=BG_CARD, fg=TEXT_MUTED, font=self._f(8, "bold")).pack(anchor="w", pady=(0, 6))

        self.btn_ar = ModernButton(
            card2,
            text="Solución en Realidad Aumentada",
            icon="diamond",
            accent=ACCENT_EMERALD,
            command=self._on_solve_ar,
            font_main=self._f(9, "bold"),
            font_badge=self._f(7, "bold"),
            height=37,
        )
        self.btn_ar.pack(fill=tk.X, pady=(0, 5))

        self.btn_tutor = ModernButton(
            card2,
            text="Tutor Paso a Paso (Pistas AR)",
            icon="star",
            accent=ACCENT_AMBER,
            command=self._on_tutor_mode,
            font_main=self._f(9, "bold"),
            font_badge=self._f(7, "bold"),
            height=37,
        )
        self.btn_tutor.pack(fill=tk.X, pady=(0, 5))

        self.btn_vr_robot = ModernButton(
            card2,
            text="Robot en Realidad Virtual",
            icon="target",
            accent=ACCENT_VIOLET,
            command=self._on_launch_vr_robot,
            font_main=self._f(9, "bold"),
            font_badge=self._f(7, "bold"),
            height=37,
        )
        self.btn_vr_robot.pack(fill=tk.X, pady=(0, 5))

        self.btn_robot = ModernButton(
            card2,
            text="Simulador 3D (PyBullet)",
            icon="play",
            accent=ACCENT_BLUE,
            command=self._on_launch_robot,
            font_main=self._f(9, "bold"),
            font_badge=self._f(7, "bold"),
            height=37,
        )
        self.btn_robot.pack(fill=tk.X, pady=(0, 6))

        self.btn_clear = ModernButton(
            card2,
            text="Limpiar / Nuevo tablero",
            icon="refresh",
            accent=TEXT_SECONDARY,
            command=self._on_clear,
            font_main=self._f(8, "normal"),
            font_badge=self._f(7, "bold"),
            height=32,
            base_bg=BG_VIEWPORT,
        )
        self.btn_clear.pack(fill=tk.X)

        # Tarjeta 3: Ajustes y Fuente
        card3 = self._make_card(sidebar, pady_bottom=0)
        tk.Label(card3, text="AJUSTES Y ENTRADA", bg=BG_CARD, fg=TEXT_MUTED, font=self._f(8, "bold")).pack(anchor="w", pady=(0, 6))

        speed_row = tk.Frame(card3, bg=BG_CARD)
        speed_row.pack(fill=tk.X, pady=(0, 6))
        tk.Label(speed_row, text="Velocidad robot", bg=BG_CARD, fg=TEXT_SECONDARY, font=self._f(9)).pack(side=tk.LEFT)
        self.speed_selector = SpeedSelector(
            speed_row,
            options=["1.0x", "2.0x", "4.0x"],
            initial="2.0x",
            font_btn=self._f(8, "bold"),
            on_change=self._on_speed_changed,
        )
        self.speed_selector.pack(side=tk.RIGHT)

        self.preplace_var = tk.BooleanVar(value=False)
        tk.Checkbutton(
            card3,
            text="Pistas iniciales ya en tablero (PyBullet)",
            variable=self.preplace_var,
            bg=BG_CARD,
            fg=TEXT_SECONDARY,
            selectcolor=BG_VIEWPORT,
            activebackground=BG_CARD,
            activeforeground=TEXT_PRIMARY,
            highlightthickness=0,
            bd=0,
            font=self._f(8),
        ).pack(anchor="w", pady=(0, 8))

        src_row = tk.Frame(card3, bg=BG_CARD)
        src_row.pack(fill=tk.X)

        self.btn_load_img = ModernButton(
            src_row,
            text="Cargar imagen",
            icon="grid",
            accent=ACCENT_BLUE,
            command=self._on_load_image_dialog,
            font_main=self._f(8, "bold"),
            font_badge=self._f(7, "bold"),
            height=32,
            base_bg=BG_VIEWPORT,
        )
        self.btn_load_img.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5))

        self.btn_use_cam = ModernButton(
            src_row,
            text="Usar cámara",
            icon="camera",
            accent=ACCENT_EMERALD,
            command=self._on_use_camera,
            font_main=self._f(8, "bold"),
            font_badge=self._f(7, "bold"),
            height=32,
            base_bg=BG_VIEWPORT,
        )
        self.btn_use_cam.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(5, 0))

    def _bind_shortcuts(self) -> None:
        self.root.bind("<a>", lambda _e: self._on_solve_ar())
        self.root.bind("<t>", lambda _e: self._on_tutor_mode())
        self.root.bind("<v>", lambda _e: self._on_launch_vr_robot())
        self.root.bind("<i>", lambda _e: self._on_toggle_inspector())
        self.root.bind("<e>", lambda _e: self._on_toggle_axes_flow())
        self.root.bind("<c>", lambda _e: self._on_capture_snapshot())
        self.root.bind("<r>", lambda _e: self._on_clear())
        self.root.bind("<Right>", lambda _e: self._on_tutor_next())
        self.root.bind("<space>", lambda _e: self._on_tutor_next())
        self.root.bind("<Left>", lambda _e: self._on_tutor_prev())

    def _open_camera(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        cap = cv2.VideoCapture(self.camera_index)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.req_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.req_height)
            self._cap = cap
            self.controller.set_allow_full_image(False)
            self._source_label_text = f"Cámara en vivo (#{self.camera_index})"
        else:
            cap.release()
            self._source_label_text = "Sin cámara"
            self._set_temp_status(f"No se pudo abrir la cámara {self.camera_index}. Usa 'Cargar imagen'.", "error", 8.0)

    def _load_static_image(self, path: Path) -> None:
        img = cv2.imread(str(path))
        if img is None:
            self._set_temp_status(f"No se pudo leer la imagen: {path.name}", "error", 4.0)
            return
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self.controller.reset()
        self.controller.set_allow_full_image(True)
        self._static_image = img
        self._source_label_text = f"Imagen: {path.name}"
        with self._frame_lock:
            self._latest_frame = img.copy()

    def _capture_loop(self) -> None:
        while self._running:
            if self._static_image is not None:
                with self._frame_lock:
                    self._latest_frame = self._static_image.copy()
                time.sleep(0.05)
                continue

            if self._cap is not None and self._cap.isOpened():
                ret, frame = self._cap.read()
                if ret and frame is not None:
                    with self._frame_lock:
                        self._latest_frame = frame
                else:
                    time.sleep(0.02)
            else:
                time.sleep(0.08)

    def _vision_loop(self) -> None:
        while self._running:
            frame = None
            with self._frame_lock:
                if self._latest_frame is not None:
                    frame = self._latest_frame.copy()
            if frame is not None:
                try:
                    self.controller.process_worker_frame(frame)
                except Exception:
                    pass
                time.sleep(0.02)
            else:
                time.sleep(0.04)

    def _set_temp_status(self, text: str, kind: str, duration: float = 3.0) -> None:
        self._override_status = (text, kind, time.monotonic() + duration)

    def _on_speed_changed(self, speed: float) -> None:
        self.controller.set_vr_speed(speed)

    def _on_solve_ar(self) -> None:
        ok, msg = self.controller.activate_ar_solution()
        self._set_temp_status(msg, "ar" if ok else "error", 3.5)

    def _on_tutor_mode(self) -> None:
        ok, msg = self.controller.activate_tutor_mode()
        self._set_temp_status(msg, "tutor" if ok else "error", 3.5)

    def _on_tutor_next(self) -> None:
        self.controller.tutor_next_step()

    def _on_tutor_prev(self) -> None:
        self.controller.tutor_prev_step()

    def _on_launch_vr_robot(self) -> None:
        speed = self.speed_selector.get_speed_float()
        ok, msg = self.controller.activate_vr_robot(speed=speed)
        self._set_temp_status(msg, "vr" if ok else "error", 3.5)

    def _on_restart_vr(self) -> None:
        self.controller.restart_vr_robot()
        self._set_temp_status("Reiniciando animación del Robot VR...", "vr", 2.0)

    def _on_toggle_inspector(self) -> None:
        nxt = not self.controller.is_inspector_mode()
        self.controller.set_inspector_mode(nxt)
        self._set_temp_status(
            "Inspector CV 2x2 activado (Canny, Homografía, Perfiles 1D, Confianza)." if nxt else "Inspector CV desactivado.",
            "detected" if nxt else "idle",
            2.5,
        )

    def _on_toggle_axes_flow(self) -> None:
        nxt = not self.controller.is_axes_flow_overlay()
        self.controller.set_axes_flow_overlay(nxt)
        self._set_temp_status(
            "Ejes 3D (PnP) y flujo óptico Lucas-Kanade activados." if nxt else "Ejes 3D y flujo óptico desactivados.",
            "detected" if nxt else "idle",
            2.5,
        )

    def _on_capture_snapshot(self) -> None:
        img = self._last_rendered_bgr
        if img is None:
            self._set_temp_status("No hay ningún frame disponible para capturar.", "warn", 2.5)
            return
        CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = CAPTURES_DIR / f"marupeke_{stamp}.png"
        if cv2.imwrite(str(out_path), img):
            self._set_temp_status(f"Captura guardada: captures/{out_path.name}", "ar", 3.5)
        else:
            self._set_temp_status("No se pudo guardar la captura.", "error", 3.0)

    def _on_launch_robot(self) -> None:
        solve_res, msg = self.controller.get_solve_result_for_robot()
        if solve_res is None:
            self._set_temp_status(msg, "error", 3.5)
            return

        if not PICK_AND_PLACE_SCRIPT.is_file():
            self._set_temp_status(f"No se encontró {PICK_AND_PLACE_SCRIPT.name}", "error", 4.0)
            return

        if self._robot_proc is not None and self._robot_proc.poll() is None:
            self._robot_proc.terminate()
            try:
                self._robot_proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._robot_proc.kill()

        json_path = export_board_json(solve_res)
        self._temp_files.append(json_path)

        speed_val = self.speed_selector.get_speed_str()
        cmd = [
            sys.executable,
            str(PICK_AND_PLACE_SCRIPT),
            "--board-json",
            str(json_path),
            "--speed",
            speed_val,
        ]
        if self.preplace_var.get():
            cmd.append("--preplace-initial")

        self._robot_proc = subprocess.Popen(cmd, cwd=str(APP_DIR))
        self._set_temp_status(msg, "detected", 4.0)

    def _on_clear(self) -> None:
        self.controller.reset()
        self._set_temp_status("Escaneo reiniciado. Enfoca un tablero Marupeke.", "idle", 2.5)

    def _on_load_image_dialog(self) -> None:
        selected = filedialog.askopenfilename(
            title="Seleccionar imagen de Marupeke",
            filetypes=[("Imágenes", "*.png *.jpg *.jpeg *.bmp"), ("Todos", "*.*")],
        )
        if selected:
            self._load_static_image(Path(selected))

    def _on_use_camera(self) -> None:
        self._static_image = None
        self.controller.reset()
        self._open_camera()
        self._set_temp_status("Modo cámara en directo activado.", "idle", 2.5)

    def _draw_preview(
        self,
        board: Optional[List[List[str]]],
        solution: Optional[List[List[str]]],
        tutor_target: Optional[Tuple[int, int]] = None,
    ) -> None:
        cv = self.preview_canvas
        cv.delete("all")
        size = 168
        if not board:
            pts = _rounded_rect_points(10, 10, size - 10, size - 10, 12)
            cv.create_polygon(pts, smooth=True, fill=BG_VIEWPORT, outline=BORDER_MUTED, width=1.2, dash=(4, 4))
            cv.create_text(size // 2, size // 2 - 8, text="Sin tablero", fill=TEXT_MUTED, font=self._f(10, "bold"))
            cv.create_text(size // 2, size // 2 + 12, text="Enfoca un Marupeke", fill=TEXT_MUTED, font=self._f(8))
            return

        n = len(board)
        pad = 5
        step = (size - 2 * pad) / float(n)

        for r in range(n):
            y0 = pad + r * step
            y1 = y0 + step
            for c in range(n):
                x0 = pad + c * step
                x1 = x0 + step
                sym = board[r][c]
                sol_sym = solution[r][c] if solution is not None else EMPTY
                is_target = tutor_target == (r, c)

                fill_c = "#fef3c7" if is_target else "#e2e8f0"
                out_c = "#f59e0b" if is_target else "#94a3b8"
                cv.create_rectangle(x0, y0, x1, y1, fill=fill_c, outline=out_c, width=2 if is_target else 1)
                m = step * 0.22
                if sym == BLOCK:
                    cv.create_rectangle(x0 + 1.5, y0 + 1.5, x1 - 1.5, y1 - 1.5, fill="#0f172a", outline="")
                elif sym == CIRCLE:
                    cv.create_oval(x0 + m, y0 + m, x1 - m, y1 - m, outline="#1d4ed8", width=2.0)
                elif sym == CROSS:
                    cv.create_line(x0 + m, y0 + m, x1 - m, y1 - m, fill="#dc2626", width=2.0)
                    cv.create_line(x1 - m, y0 + m, x0 + m, y1 - m, fill="#dc2626", width=2.0)
                elif sol_sym == CIRCLE:
                    cv.create_oval(x0 + m, y0 + m, x1 - m, y1 - m, outline="#10b981", width=1.8, dash=(2, 2))
                elif sol_sym == CROSS:
                    cv.create_line(x0 + m, y0 + m, x1 - m, y1 - m, fill="#d97706", width=1.8, dash=(2, 2))
                    cv.create_line(x1 - m, y0 + m, x0 + m, y1 - m, fill="#d97706", width=1.8, dash=(2, 2))

    def _update_context_bar(self, snap: ControllerSnapshot) -> None:
        if snap.active_mode == "tutor" and snap.has_detection:
            self.vr_ctx_frame.pack_forget()
            if not self.tutor_ctx_frame.winfo_ismapped():
                self.tutor_ctx_frame.pack(fill=tk.BOTH, expand=True)
            if not self.context_bar.winfo_ismapped():
                self.context_bar.pack(fill=tk.X, pady=(6, 0))
            step_lbl = (
                f"Completado ({snap.tutor_total}/{snap.tutor_total})"
                if snap.tutor_step >= snap.tutor_total
                else f"Paso {snap.tutor_step + 1}/{snap.tutor_total}"
            )
            self.tutor_reason_var.set(f"{step_lbl}  •  {snap.tutor_reason}")
            return

        if snap.active_mode == "vr_robot" and snap.vr_progress is not None:
            self.tutor_ctx_frame.pack_forget()
            if not self.vr_ctx_frame.winfo_ismapped():
                self.vr_ctx_frame.pack(fill=tk.BOTH, expand=True)
            if not self.context_bar.winfo_ismapped():
                self.context_bar.pack(fill=tk.X, pady=(6, 0))

            prog = snap.vr_progress
            frac = 1.0 if prog.total <= 0 else min(1.0, prog.placed / float(prog.total))
            txt = (
                f"Robot VR: COMPLETADO ({prog.total}/{prog.total})"
                if prog.completed
                else f"Robot VR: {prog.placed} / {prog.total}"
            )
            self.vr_prog_var.set(txt)
            cv = self.vr_prog_canvas
            cv.delete("all")
            fill_w = max(0, int(round(180 * frac)))
            if fill_w > 0:
                cv.create_rectangle(0, 0, fill_w, 10, fill=ACCENT_EMERALD if prog.completed else ACCENT_VIOLET, outline="")
            return

        if self.context_bar.winfo_ismapped():
            self.context_bar.pack_forget()

    def _update_tool_pills(self) -> None:
        insp = self.controller.is_inspector_mode()
        axes = self.controller.is_axes_flow_overlay()
        self.pill_inspector.configure(
            bg=ACCENT_CYAN if insp else BG_CARD_ALT,
            fg=BG_MAIN if insp else TEXT_SECONDARY,
            highlightbackground=ACCENT_CYAN if insp else BORDER_MUTED,
        )
        self.pill_axes.configure(
            bg=ACCENT_CYAN if axes else BG_CARD_ALT,
            fg=BG_MAIN if axes else TEXT_SECONDARY,
            highlightbackground=ACCENT_CYAN if axes else BORDER_MUTED,
        )

    def _ui_tick(self) -> None:
        if not self._running:
            return

        frame = None
        with self._frame_lock:
            if self._latest_frame is not None:
                frame = self._latest_frame.copy()

        if frame is not None:
            rendered = self.controller.render_display_frame(frame)
            self._last_rendered_bgr = rendered
            lw = max(320, self.video_label.winfo_width())
            lh = max(240, self.video_label.winfo_height())
            fh, fw = rendered.shape[:2]
            scale = min(lw / float(fw), lh / float(fh))
            nw = max(1, int(round(fw * scale)))
            nh = max(1, int(round(fh * scale)))
            resized = cv2.resize(rendered, (nw, nh), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(rgb)
            self._photo_ref = ImageTk.PhotoImage(image=img_pil)
            self.video_label.configure(image=self._photo_ref, text="")

        snap = self.controller.get_snapshot()
        status_text, status_kind = snap.status_text, snap.status_kind
        if self._override_status is not None:
            o_text, o_kind, o_exp = self._override_status
            if time.monotonic() <= o_exp:
                status_text, status_kind = o_text, o_kind
            else:
                self._override_status = None

        kind_color_map = {
            "idle": TEXT_MUTED,
            "warn": ACCENT_AMBER,
            "detected": ACCENT_BLUE,
            "ar": ACCENT_EMERALD,
            "tutor": ACCENT_AMBER,
            "vr": ACCENT_VIOLET,
            "error": ACCENT_RED,
        }
        accent_col = kind_color_map.get(status_kind, TEXT_SECONDARY)

        self.status_var.set(status_text)
        self.status_stripe.configure(bg=accent_col)
        self.status_label.configure(fg=TEXT_PRIMARY if status_kind != "idle" else TEXT_SECONDARY)

        if snap.telemetry is not None and snap.has_detection:
            self.telemetry_pill_var.set(f"{snap.telemetry.sharpness_label}  •  3D: {snap.telemetry.tilt_deg:.0f}°")
            if not self.telemetry_pill.winfo_ismapped():
                self.telemetry_pill.pack(side=tk.LEFT, padx=(0, 8), before=self.auto_pill)
            self.opt_metrics_var.set(f"Luz: {snap.telemetry.illum_label}  •  Conf: {snap.telemetry.mean_confidence:.0f}%")
        else:
            if self.telemetry_pill.winfo_ismapped():
                self.telemetry_pill.pack_forget()
            self.opt_metrics_var.set("")

        if snap.grid_size is not None:
            self.auto_pill.configure(text=f"AUTO  •  {snap.grid_size}x{snap.grid_size}", fg=TEXT_PRIMARY)
        else:
            self.auto_pill.configure(text="AUTO  6x6–10x10", fg=TEXT_SECONDARY)

        pill_labels = {
            "idle": "ESPERANDO TABLERO",
            "warn": "AJUSTANDO LECTURA",
            "detected": "TABLERO LISTO",
            "ar": "AR ACTIVA",
            "tutor": "TUTOR AR ACTIVO",
            "vr": "ROBOT VR ACTIVO",
            "error": "ERROR EN TABLERO",
        }
        self.header_dot_canvas.itemconfigure(self.header_dot_oval, fill=accent_col)
        self.header_pill_var.set(pill_labels.get(status_kind, "ACTIVO"))
        self.header_status_frame.configure(highlightbackground=accent_col if snap.has_detection else BORDER_MUTED)

        vp_border = accent_col if snap.has_detection else BORDER_SUBTLE
        self.viewport_card.configure(highlightbackground=vp_border)

        self.source_var.set(f"Fuente: {self._source_label_text}")
        self._update_context_bar(snap)
        self._update_tool_pills()
        self._draw_preview(snap.board_preview, snap.solution_preview, tutor_target=snap.tutor_target_cell)

        self.btn_ar.set_state(active=(snap.active_mode == "ar"), disabled=False)
        self.btn_tutor.set_state(active=(snap.active_mode == "tutor"), disabled=False)
        self.btn_vr_robot.set_state(active=(snap.active_mode == "vr_robot"), disabled=False)
        self.btn_robot.set_state(active=False, disabled=False)

        self.root.after(30, self._ui_tick)

    def close(self) -> None:
        self._running = False
        self.controller.close()
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        if self._robot_proc is not None and self._robot_proc.poll() is None:
            self._robot_proc.terminate()
            try:
                self._robot_proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                self._robot_proc.kill()
        for tmp_p in self._temp_files:
            try:
                tmp_p.unlink(missing_ok=True)
            except OSError:
                pass
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detección automática de tableros Marupeke (6x6-10x10) con AR, Tutor, Robot VR y PyBullet."
    )
    parser.add_argument("--camera", type=int, default=0, help="Índice de la cámara del portátil (por defecto: 0).")
    parser.add_argument("--image", type=Path, default=None, help="Imagen opcional en lugar de cámara en vivo.")
    parser.add_argument("--width", type=int, default=1280, help="Ancho solicitado a la cámara.")
    parser.add_argument("--height", type=int, default=720, help="Alto solicitado a la cámara.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    app = MarupekeCameraApp(
        camera_index=args.camera,
        image_path=args.image,
        width=args.width,
        height=args.height,
    )
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
