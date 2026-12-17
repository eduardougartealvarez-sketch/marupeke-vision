"""
Motor de Robot en Realidad Virtual (AR) sobre cámara en directo.

Calcula la pose 3D del tablero detectado mediante PnP (solvePnP), posiciona una
escena PyBullet headless (sin suelo) con el brazo Franka Panda + dispensadores +
piezas 3D ('O' y 'X') sincronizada con la cámara, y compone al robot resolviendo
el Marupeke directamente sobre el tablero real del frame.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    import pybullet as p
    import pybullet_data
    _HAS_PYBULLET = True
except Exception:
    p = None  # type: ignore[assignment]
    pybullet_data = None  # type: ignore[assignment]
    _HAS_PYBULLET = False

from marupeke_solver import CIRCLE, CROSS, SolveResult
from marupeke_vision import _order_quad_points, draw_ar_quad_frame

# Dimensiones del tablero en el mundo virtual 3D (metros)
VR_BOARD_SIZE = 0.26
VR_BOARD_HALF = VR_BOARD_SIZE / 2.0

# Posición del robot y dispensadores respecto al centro del tablero (0, 0, 0)
ROBOT_BASE_POS = [0.0, 0.175, 0.0]
ROBOT_BASE_YAW = -math.pi / 2.0
ROBOT_SCALE = 0.42

DISPENSER_CIRCLE_XY = (-0.165, 0.065)
DISPENSER_CROSS_XY = (0.165, 0.065)

PIECE_HALF_H = 0.0045
SAFE_Z = 0.085
PICK_Z = 0.019
PLACE_Z = 0.018
GRIP_PIECE_OFFSET = 0.009

# Parámetros del Franka Panda
EE_LINK = 11
LOWER_LIMITS = [-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973]
UPPER_LIMITS = [2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973]
JOINT_RANGES = [5.8, 3.5, 5.8, 3.0, 5.8, 3.8, 5.8]
REST_POSES = [0.0, -0.58, 0.0, -2.18, 0.0, 1.62, 0.78]


@dataclass
class VRProgress:
    placed: int
    total: int
    completed: bool
    current_move: Optional[Tuple[int, int, str]]
    label: str
    using_pybullet: bool


def cell_to_world_xy(r: int, c: int, n: int) -> Tuple[float, float]:
    """Convierte celda (fila, col) en coordenadas (X, Y) sobre el plano Z=0 del tablero."""
    cell = VR_BOARD_SIZE / float(n)
    x = -VR_BOARD_HALF + (c + 0.5) * cell
    y = VR_BOARD_HALF - (r + 0.5) * cell
    return x, y


def _smoothstep(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def _lerp(a: float, b: float, u: float) -> float:
    return a + (b - a) * u


def estimate_board_pose(
    board_quad: np.ndarray,
    frame_w: int,
    frame_h: int,
    prev_rvec: Optional[np.ndarray] = None,
    prev_tvec: Optional[np.ndarray] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, List[float], List[float]]]:
    """
    Estima la pose 3D del tablero (rvec, tvec, K, gl_view_colmajor, gl_proj_colmajor)
    a partir de sus 4 esquinas ordenadas [TL, TR, BR, BL].
    """
    if board_quad is None or board_quad.shape != (4, 2) or frame_w <= 0 or frame_h <= 0:
        return None

    h_world = VR_BOARD_HALF
    obj_pts = np.array(
        [
            [-h_world, h_world, 0.0],
            [h_world, h_world, 0.0],
            [h_world, -h_world, 0.0],
            [-h_world, -h_world, 0.0],
        ],
        dtype=np.float32,
    )
    img_pts = _order_quad_points(board_quad).astype(np.float32)

    f = 0.90 * float(max(frame_w, frame_h))
    cx = frame_w * 0.5
    cy = frame_h * 0.5
    K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.zeros((4, 1), dtype=np.float64)

    rvec_sel: Optional[np.ndarray] = None
    tvec_sel: Optional[np.ndarray] = None

    try:
        ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(
            obj_pts, img_pts, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE
        )
    except Exception:
        ok, rvecs, tvecs = False, [], []

    valid_sols: List[Tuple[np.ndarray, np.ndarray]] = []
    if ok and len(rvecs) > 0:
        for rv, tv in zip(rvecs, tvecs):
            if float(tv[2, 0]) <= 0.05:
                continue
            R, _ = cv2.Rodrigues(rv)
            cam_pos = -(R.T @ tv).reshape(3)
            if float(cam_pos[2]) > 0.02:
                valid_sols.append((rv.astype(np.float64), tv.astype(np.float64)))

    if valid_sols:
        if prev_rvec is not None and len(valid_sols) > 1:
            rvec_sel, tvec_sel = min(
                valid_sols,
                key=lambda pair: float(np.linalg.norm(pair[0] - prev_rvec)),
            )
        else:
            rvec_sel, tvec_sel = valid_sols[0]
    else:
        ok_it, rv_it, tv_it = cv2.solvePnP(
            obj_pts, img_pts, K, dist, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not ok_it or float(tv_it[2, 0]) <= 0.05:
            return None
        rvec_sel = rv_it.astype(np.float64)
        tvec_sel = tv_it.astype(np.float64)

    # Suavizado exponencial suave de pose
    if prev_rvec is not None and prev_tvec is not None:
        dt = float(np.linalg.norm(tvec_sel - prev_tvec))
        dr = float(np.linalg.norm(rvec_sel - prev_rvec))
        if dt < 0.14 and dr < 0.65:
            alpha = 0.45
            rvec_sel = alpha * rvec_sel + (1.0 - alpha) * prev_rvec
            tvec_sel = alpha * tvec_sel + (1.0 - alpha) * prev_tvec

    R, _ = cv2.Rodrigues(rvec_sel)
    view_4x4 = np.eye(4, dtype=np.float64)
    view_4x4[:3, :3] = R
    view_4x4[:3, 3] = tvec_sel.reshape(3)

    # Convertir ejes cámara OpenCV (+X der, +Y abajo, +Z frente) -> OpenGL (+X der, +Y arriba, -Z frente)
    cv_to_gl = np.diag([1.0, -1.0, -1.0, 1.0])
    gl_view = cv_to_gl @ view_4x4
    gl_view_col = gl_view.T.reshape(-1).astype(float).tolist()

    near = 0.02
    far = 5.0
    P = np.zeros((4, 4), dtype=np.float64)
    P[0, 0] = 2.0 * f / float(frame_w)
    P[0, 2] = 1.0 - (2.0 * cx / float(frame_w))
    P[1, 1] = 2.0 * f / float(frame_h)
    P[1, 2] = (2.0 * cy / float(frame_h)) - 1.0
    P[2, 2] = -(far + near) / (far - near)
    P[2, 3] = -(2.0 * far * near) / (far - near)
    P[3, 2] = -1.0
    gl_proj_col = P.T.reshape(-1).astype(float).tolist()

    return rvec_sel, tvec_sel, K, gl_view_col, gl_proj_col


class VirtualRobotAREngine:
    """
    Motor de animación y renderizado 3D del Franka Panda resolviendo el Marupeke
    en Realidad Virtual sobre la imagen de cámara.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()

        self._active = False
        self._visible = False
        self._speed = 2.0
        self._grid_size = 6
        self._moves: List[Tuple[int, int, str]] = []
        self._scene_token = 0
        self._anim_elapsed = 0.0
        self._last_step_ts = time.monotonic()

        self._frame_w = 640
        self._frame_h = 480
        self._latest_quad: Optional[np.ndarray] = None
        self._prev_rvec: Optional[np.ndarray] = None
        self._prev_tvec: Optional[np.ndarray] = None
        self._latest_pose: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, List[float], List[float]]] = None

        # Salida del renderizado lista para composición rápida en el hilo de UI
        self._rendered_rgb: Optional[np.ndarray] = None
        self._rendered_alpha: Optional[np.ndarray] = None
        self._rendered_size: Tuple[int, int] = (0, 0)
        self._progress = VRProgress(
            placed=0,
            total=0,
            completed=False,
            current_move=None,
            label="ROBOT VR",
            using_pybullet=_HAS_PYBULLET,
        )

        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

    def start_session(self, solve_result: SolveResult, speed: float = 2.0) -> None:
        """Inicia una nueva secuencia de resolución con el Robot VR."""
        if not solve_result.solved or solve_result.solution is None:
            raise ValueError("Se requiere una solución válida para iniciar el Robot VR.")
        n = len(solve_result.initial_board)
        moves = [(int(r), int(c), str(sym)) for r, c, sym in solve_result.move_order]

        with self._lock:
            self._active = True
            self._visible = True
            self._speed = max(0.5, float(speed))
            self._grid_size = n
            self._moves = moves
            self._scene_token += 1
            self._anim_elapsed = 0.0
            self._last_step_ts = time.monotonic()
            self._prev_rvec = None
            self._prev_tvec = None
            self._latest_pose = None
            self._rendered_rgb = None
            self._rendered_alpha = None
            self._progress = VRProgress(
                placed=0,
                total=len(moves),
                completed=(len(moves) == 0),
                current_move=moves[0] if moves else None,
                label=f"ROBOT VR {n}x{n}",
                using_pybullet=_HAS_PYBULLET,
            )
        self._wake_event.set()

    def restart(self) -> None:
        """Reinicia la animación desde la primera pieza sobre el tablero actual."""
        with self._lock:
            if not self._active:
                return
            self._scene_token += 1
            self._anim_elapsed = 0.0
            self._last_step_ts = time.monotonic()
            self._rendered_rgb = None
            self._rendered_alpha = None
            self._progress = VRProgress(
                placed=0,
                total=len(self._moves),
                completed=(len(self._moves) == 0),
                current_move=self._moves[0] if self._moves else None,
                label=f"ROBOT VR {self._grid_size}x{self._grid_size}",
                using_pybullet=self._progress.using_pybullet,
            )
        self._wake_event.set()

    def stop(self) -> None:
        """Desactiva el modo Robot VR y limpia el buffer de renderizado."""
        with self._lock:
            self._active = False
            self._visible = False
            self._scene_token += 1
            self._rendered_rgb = None
            self._rendered_alpha = None
            self._latest_quad = None
            self._prev_rvec = None
            self._prev_tvec = None
            self._latest_pose = None
        self._wake_event.set()

    def set_speed(self, speed: float) -> None:
        with self._lock:
            self._speed = max(0.5, float(speed))

    def set_visible(self, visible: bool) -> None:
        with self._lock:
            if visible and not self._visible:
                self._last_step_ts = time.monotonic()
            self._visible = visible

    def update_board_pose(self, board_quad: np.ndarray, frame_w: int, frame_h: int) -> None:
        """Actualiza la pose 3D del tablero a partir del cuadrilátero seguido en cámara."""
        with self._lock:
            prev_r = self._prev_rvec
            prev_t = self._prev_tvec
        pose = estimate_board_pose(board_quad, frame_w, frame_h, prev_r, prev_t)
        with self._lock:
            self._frame_w = frame_w
            self._frame_h = frame_h
            self._latest_quad = _order_quad_points(board_quad)
            self._visible = True
            if pose is not None:
                self._prev_rvec = pose[0]
                self._prev_tvec = pose[1]
                self._latest_pose = pose
        self._wake_event.set()

    def get_progress(self) -> VRProgress:
        with self._lock:
            return VRProgress(
                placed=self._progress.placed,
                total=self._progress.total,
                completed=self._progress.completed,
                current_move=self._progress.current_move,
                label=self._progress.label,
                using_pybullet=self._progress.using_pybullet,
            )

    def _compute_anim_state_locked(self, now: float) -> Tuple[int, Optional[Tuple[int, int, str]], List[float], float, Optional[Tuple[float, float, float]], bool]:
        """Calcula el estado cinemático actual del robot y las piezas colocadas."""
        if self._visible:
            dt = min(0.10, max(0.0, now - self._last_step_ts))
            self._anim_elapsed += dt * self._speed
        self._last_step_ts = now

        n = self._grid_size
        moves = self._moves
        total = len(moves)
        move_dur = 1.45  # segundos base por pieza a 1.0x

        if total == 0:
            return 0, None, [0.0, 0.25, SAFE_Z], 0.022, None, True

        idx = int(self._anim_elapsed // move_dur)
        if idx >= total:
            # Animación terminada: regresar suave a pose de reposo
            return total, None, [0.0, 0.22, SAFE_Z + 0.02], 0.022, None, True

        u = (self._anim_elapsed - idx * move_dur) / move_dur
        r, c, sym = moves[idx]
        sx, sy = DISPENSER_CIRCLE_XY if sym == CIRCLE else DISPENSER_CROSS_XY
        dx, dy = cell_to_world_xy(r, c, n)

        gripper_open = 0.016
        gripper_closed = 0.004
        carried_pos: Optional[Tuple[float, float, float]] = None

        if idx > 0:
            pr, pc, _ = moves[idx - 1]
            start_x, start_y = cell_to_world_xy(pr, pc, n)
        else:
            start_x, start_y = 0.04, 0.04

        if u < 0.18:
            t = _smoothstep(u / 0.18)
            ee = [_lerp(start_x, sx, t), _lerp(start_y, sy, t), SAFE_Z]
            grip = gripper_open
        elif u < 0.30:
            t = _smoothstep((u - 0.18) / 0.12)
            ee = [sx, sy, _lerp(SAFE_Z, PICK_Z, t)]
            grip = gripper_open
        elif u < 0.38:
            t = _smoothstep((u - 0.30) / 0.08)
            ee = [sx, sy, PICK_Z]
            grip = _lerp(gripper_open, gripper_closed, t)
            carried_pos = (sx, sy, PICK_Z - GRIP_PIECE_OFFSET)
        elif u < 0.70:
            t = _smoothstep((u - 0.38) / 0.32)
            arc_z = math.sin(math.pi * t) * 0.068
            ee = [_lerp(sx, dx, t), _lerp(sy, dy, t), PICK_Z + arc_z]
            grip = gripper_closed
            carried_pos = (ee[0], ee[1], ee[2] - GRIP_PIECE_OFFSET)
        elif u < 0.83:
            t = _smoothstep((u - 0.70) / 0.13)
            ee = [dx, dy, _lerp(SAFE_Z * 0.85, PLACE_Z, t)]
            grip = gripper_closed
            carried_pos = (dx, dy, max(PIECE_HALF_H, ee[2] - GRIP_PIECE_OFFSET))
        elif u < 0.90:
            t = _smoothstep((u - 0.83) / 0.07)
            ee = [dx, dy, PLACE_Z]
            grip = _lerp(gripper_closed, gripper_open, t)
        else:
            t = _smoothstep((u - 0.90) / 0.10)
            ee = [dx, dy, _lerp(PLACE_Z, SAFE_Z, t)]
            grip = gripper_open

        placed_count = idx + (1 if u >= 0.83 else 0)
        return placed_count, (r, c, sym), ee, grip, carried_pos, False

    def _create_vr_dispenser(self, cid: int, xy: Tuple[float, float], color_rgba: List[float]) -> int:
        col = p.createCollisionShape(p.GEOM_CYLINDER, radius=0.028, height=0.006, physicsClientId=cid)
        vis = p.createVisualShape(
            p.GEOM_CYLINDER,
            radius=0.028,
            length=0.006,
            rgbaColor=color_rgba,
            physicsClientId=cid,
        )
        return p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=col,
            baseVisualShapeIndex=vis,
            basePosition=[xy[0], xy[1], 0.003],
            physicsClientId=cid,
        )

    def _create_vr_piece(self, cid: int, sym: str, pos_xyz: Tuple[float, float, float], cell_size: float) -> int:
        if sym == CIRCLE:
            rad = cell_size * 0.32
            col = p.createCollisionShape(p.GEOM_CYLINDER, radius=rad, height=PIECE_HALF_H * 2, physicsClientId=cid)
            # Dos cilindros concéntricos (aro azul + centro blanco) para leerse claramente como 'O'
            vis = p.createVisualShapeArray(
                shapeTypes=[p.GEOM_CYLINDER, p.GEOM_CYLINDER],
                radii=[rad, rad * 0.50],
                lengths=[PIECE_HALF_H * 2, PIECE_HALF_H * 2.15],
                visualFramePositions=[[0, 0, 0], [0, 0, 0.0005]],
                rgbaColors=[[0.08, 0.58, 0.98, 1.0], [0.96, 0.98, 1.0, 1.0]],
                physicsClientId=cid,
            )
            return p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=col,
                baseVisualShapeIndex=vis,
                basePosition=list(pos_xyz),
                physicsClientId=cid,
            )

        half_len = cell_size * 0.34
        half_w = cell_size * 0.095
        ext = [half_len, half_w, PIECE_HALF_H]
        q1 = p.getQuaternionFromEuler([0, 0, math.pi / 4.0])
        q2 = p.getQuaternionFromEuler([0, 0, -math.pi / 4.0])
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=ext, physicsClientId=cid)
        vis = p.createVisualShapeArray(
            shapeTypes=[p.GEOM_BOX, p.GEOM_BOX],
            halfExtents=[ext, ext],
            visualFramePositions=[[0, 0, 0], [0, 0, 0]],
            visualFrameOrientations=[q1, q2],
            rgbaColors=[[0.96, 0.24, 0.30, 1.0], [0.96, 0.24, 0.30, 1.0]],
            physicsClientId=cid,
        )
        return p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=col,
            baseVisualShapeIndex=vis,
            basePosition=list(pos_xyz),
            physicsClientId=cid,
        )

    def _worker_loop(self) -> None:
        cid: Optional[int] = None
        robot_id: Optional[int] = None
        built_token = -1
        placed_bodies: Dict[int, int] = {}
        dispenser_o_piece: Optional[int] = None
        dispenser_x_piece: Optional[int] = None
        carried_o_piece: Optional[int] = None
        carried_x_piece: Optional[int] = None
        pybullet_ok = _HAS_PYBULLET

        def _cleanup_scene() -> None:
            nonlocal robot_id, dispenser_o_piece, dispenser_x_piece, carried_o_piece, carried_x_piece
            if cid is not None and p is not None and p.isConnected(cid):
                p.resetSimulation(physicsClientId=cid)
            robot_id = None
            placed_bodies.clear()
            dispenser_o_piece = None
            dispenser_x_piece = None
            carried_o_piece = None
            carried_x_piece = None

        try:
            while not self._stop_event.is_set():
                with self._lock:
                    active = self._active
                    visible = self._visible
                    token = self._scene_token
                    pose = self._latest_pose
                    fw, fh = self._frame_w, self._frame_h
                    n = self._grid_size
                    moves = list(self._moves)

                if not active:
                    if built_token != -1:
                        _cleanup_scene()
                        built_token = -1
                    self._wake_event.wait(timeout=0.08)
                    self._wake_event.clear()
                    continue

                if not visible or pose is None:
                    time.sleep(0.025)
                    continue

                now = time.monotonic()
                with self._lock:
                    placed_count, current_move, ee_target, grip, carried_pos, completed = self._compute_anim_state_locked(now)
                    progress_label = f"ROBOT VR {n}x{n}"
                    self._progress = VRProgress(
                        placed=placed_count,
                        total=len(moves),
                        completed=completed,
                        current_move=current_move,
                        label=progress_label,
                        using_pybullet=pybullet_ok,
                    )

                if not pybullet_ok:
                    rgb, alpha = self._render_opencv_fallback(
                        pose, fw, fh, n, moves, placed_count, current_move, ee_target, carried_pos
                    )
                    with self._lock:
                        self._rendered_rgb = rgb
                        self._rendered_alpha = alpha
                        self._rendered_size = (fw, fh)
                    time.sleep(0.03)
                    continue

                # Inicializar cliente PyBullet DIRECT una sola vez dentro de este hilo
                if cid is None or not p.isConnected(cid):
                    try:
                        cid = p.connect(p.DIRECT)
                        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=cid)
                    except Exception:
                        pybullet_ok = False
                        continue

                # Reconstruir escena cuando cambia el tablero o se reinicia
                if built_token != token:
                    try:
                        _cleanup_scene()
                        robot_id = p.loadURDF(
                            "franka_panda/panda.urdf",
                            basePosition=ROBOT_BASE_POS,
                            baseOrientation=p.getQuaternionFromEuler([0.0, 0.0, ROBOT_BASE_YAW]),
                            useFixedBase=True,
                            globalScaling=ROBOT_SCALE,
                            physicsClientId=cid,
                        )
                        for j in range(7):
                            p.resetJointState(robot_id, j, REST_POSES[j], physicsClientId=cid)

                        # Pedestal compacto bajo el robot
                        ped_col = p.createCollisionShape(p.GEOM_CYLINDER, radius=0.052, height=0.010, physicsClientId=cid)
                        ped_vis = p.createVisualShape(
                            p.GEOM_CYLINDER,
                            radius=0.052,
                            length=0.010,
                            rgbaColor=[0.14, 0.17, 0.24, 1.0],
                            physicsClientId=cid,
                        )
                        p.createMultiBody(
                            baseMass=0,
                            baseCollisionShapeIndex=ped_col,
                            baseVisualShapeIndex=ped_vis,
                            basePosition=[ROBOT_BASE_POS[0], ROBOT_BASE_POS[1], 0.005],
                            physicsClientId=cid,
                        )

                        # Dispensadores de piezas 'O' (azul) y 'X' (rojo)
                        self._create_vr_dispenser(cid, DISPENSER_CIRCLE_XY, [0.16, 0.45, 0.85, 0.92])
                        self._create_vr_dispenser(cid, DISPENSER_CROSS_XY, [0.85, 0.22, 0.28, 0.92])

                        cell_size = VR_BOARD_SIZE / float(n)
                        dispenser_o_piece = self._create_vr_piece(
                            cid, CIRCLE, (DISPENSER_CIRCLE_XY[0], DISPENSER_CIRCLE_XY[1], PIECE_HALF_H + 0.006), cell_size
                        )
                        dispenser_x_piece = self._create_vr_piece(
                            cid, CROSS, (DISPENSER_CROSS_XY[0], DISPENSER_CROSS_XY[1], PIECE_HALF_H + 0.006), cell_size
                        )
                        carried_o_piece = self._create_vr_piece(cid, CIRCLE, (0.0, 0.0, -5.0), cell_size)
                        carried_x_piece = self._create_vr_piece(cid, CROSS, (0.0, 0.0, -5.0), cell_size)
                        built_token = token
                    except Exception:
                        pybullet_ok = False
                        continue

                assert robot_id is not None

                # Actualizar pose del Franka Panda (IK o reposo)
                if completed:
                    for j in range(7):
                        curr_q = p.getJointState(robot_id, j, physicsClientId=cid)[0]
                        next_q = _lerp(curr_q, REST_POSES[j], 0.20)
                        p.resetJointState(robot_id, j, next_q, physicsClientId=cid)
                    for fj in (9, 10):
                        p.resetJointState(robot_id, fj, 0.022, physicsClientId=cid)
                else:
                    down_orn = p.getQuaternionFromEuler([math.pi, 0.0, 0.0])
                    q_sol = p.calculateInverseKinematics(
                        robot_id,
                        EE_LINK,
                        ee_target,
                        down_orn,
                        lowerLimits=LOWER_LIMITS,
                        upperLimits=UPPER_LIMITS,
                        jointRanges=JOINT_RANGES,
                        restPoses=REST_POSES,
                        maxNumIterations=60,
                        residualThreshold=1e-4,
                        physicsClientId=cid,
                    )
                    for j in range(7):
                        p.resetJointState(robot_id, j, q_sol[j], physicsClientId=cid)
                    for fj in (9, 10):
                        p.resetJointState(robot_id, fj, grip, physicsClientId=cid)

                # Crear piezas ya depositadas sobre las celdas del tablero
                cell_size = VR_BOARD_SIZE / float(n)
                q_id = [0.0, 0.0, 0.0, 1.0]
                for m_idx in range(placed_count):
                    if m_idx not in placed_bodies:
                        mr, mc, msym = moves[m_idx]
                        mx, my = cell_to_world_xy(mr, mc, n)
                        bid = self._create_vr_piece(cid, msym, (mx, my, PIECE_HALF_H), cell_size)
                        placed_bodies[m_idx] = bid

                # Posicionar pieza transportada bajo la pinza (o esconderla bajo Z=-5)
                if carried_o_piece is not None and carried_x_piece is not None:
                    if carried_pos is not None and current_move is not None:
                        ee_world = p.getLinkState(robot_id, EE_LINK, physicsClientId=cid)[0]
                        px, py, pz = ee_world[0], ee_world[1], max(PIECE_HALF_H, ee_world[2] - GRIP_PIECE_OFFSET)
                        if current_move[2] == CIRCLE:
                            p.resetBasePositionAndOrientation(carried_o_piece, [px, py, pz], q_id, physicsClientId=cid)
                            p.resetBasePositionAndOrientation(carried_x_piece, [0.0, 0.0, -5.0], q_id, physicsClientId=cid)
                        else:
                            p.resetBasePositionAndOrientation(carried_x_piece, [px, py, pz], q_id, physicsClientId=cid)
                            p.resetBasePositionAndOrientation(carried_o_piece, [0.0, 0.0, -5.0], q_id, physicsClientId=cid)
                    else:
                        p.resetBasePositionAndOrientation(carried_o_piece, [0.0, 0.0, -5.0], q_id, physicsClientId=cid)
                        p.resetBasePositionAndOrientation(carried_x_piece, [0.0, 0.0, -5.0], q_id, physicsClientId=cid)

                # Ocultar piezas de muestra en los dispensadores cuando el puzzle ya terminó
                if dispenser_o_piece is not None and dispenser_x_piece is not None:
                    oz = -5.0 if completed else (PIECE_HALF_H + 0.006)
                    p.resetBasePositionAndOrientation(
                        dispenser_o_piece, [DISPENSER_CIRCLE_XY[0], DISPENSER_CIRCLE_XY[1], oz], q_id, physicsClientId=cid
                    )
                    p.resetBasePositionAndOrientation(
                        dispenser_x_piece, [DISPENSER_CROSS_XY[0], DISPENSER_CROSS_XY[1], oz], q_id, physicsClientId=cid
                    )

                # Renderizado offscreen sincronizado con la cámara real
                _, _, _, view_mat, proj_mat = pose
                max_render = 540.0
                r_scale = min(1.0, max_render / float(max(fw, fh)))
                rw = max(160, int(round(fw * r_scale)))
                rh = max(120, int(round(fh * r_scale)))

                _, _, rgba, _, seg = p.getCameraImage(
                    width=rw,
                    height=rh,
                    viewMatrix=view_mat,
                    projectionMatrix=proj_mat,
                    renderer=p.ER_TINY_RENDERER,
                    flags=p.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX,
                    shadow=1,
                    lightDirection=[0.35, 0.25, 1.0],
                    lightAmbientCoeff=0.58,
                    lightDiffuseCoeff=0.65,
                    lightSpecularCoeff=0.32,
                    physicsClientId=cid,
                )

                rgba_arr = np.reshape(rgba, (rh, rw, 4)).astype(np.uint8)
                seg_arr = np.reshape(seg, (rh, rw))
                fg_mask = (seg_arr >= 0).astype(np.float32)
                fg_mask = cv2.GaussianBlur(fg_mask, (3, 3), 0.7)

                rgb_full = cv2.resize(rgba_arr[:, :, :3], (fw, fh), interpolation=cv2.INTER_LINEAR)
                alpha_full = cv2.resize(fg_mask, (fw, fh), interpolation=cv2.INTER_LINEAR)
                alpha_full = np.clip(alpha_full, 0.0, 1.0)

                with self._lock:
                    if self._active and self._scene_token == token:
                        self._rendered_rgb = rgb_full
                        self._rendered_alpha = alpha_full
                        self._rendered_size = (fw, fh)

                time.sleep(0.018)
        finally:
            if cid is not None and p is not None and p.isConnected(cid):
                p.disconnect(cid)

    def _render_opencv_fallback(
        self,
        pose: Tuple[np.ndarray, np.ndarray, np.ndarray, List[float], List[float]],
        fw: int,
        fh: int,
        n: int,
        moves: List[Tuple[int, int, str]],
        placed_count: int,
        current_move: Optional[Tuple[int, int, str]],
        ee_target: List[float],
        carried_pos: Optional[Tuple[float, float, float]],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Fallback geométrico 3D con OpenCV si PyBullet no estuviera disponible."""
        rvec, tvec, K, _, _ = pose
        dist = np.zeros((4, 1), dtype=np.float64)
        canvas = np.zeros((fh, fw, 3), dtype=np.uint8)
        mask = np.zeros((fh, fw), dtype=np.uint8)

        def proj(pt3d: Tuple[float, float, float]) -> Tuple[int, int]:
            arr = np.array([[pt3d]], dtype=np.float32)
            out, _ = cv2.projectPoints(arr, rvec, tvec, K, dist)
            return int(round(out[0, 0, 0])), int(round(out[0, 0, 1]))

        cell = VR_BOARD_SIZE / float(n)
        rad = cell * 0.30
        for m_idx in range(placed_count):
            mr, mc, msym = moves[m_idx]
            mx, my = cell_to_world_xy(mr, mc, n)
            if msym == CIRCLE:
                pts = np.array(
                    [
                        proj((mx + rad * math.cos(a), my + rad * math.sin(a), 0.005))
                        for a in np.linspace(0, 2 * math.pi, 18, endpoint=False)
                    ],
                    dtype=np.int32,
                )
                cv2.polylines(canvas, [pts], True, (250, 150, 20), 4, cv2.LINE_AA)
                cv2.polylines(mask, [pts], True, 240, 4, cv2.LINE_AA)
            else:
                p1, p2 = proj((mx - rad, my - rad, 0.005)), proj((mx + rad, my + rad, 0.005))
                p3, p4 = proj((mx + rad, my - rad, 0.005)), proj((mx - rad, my + rad, 0.005))
                cv2.line(canvas, p1, p2, (75, 60, 245), 4, cv2.LINE_AA)
                cv2.line(canvas, p3, p4, (75, 60, 245), 4, cv2.LINE_AA)
                cv2.line(mask, p1, p2, 240, 4, cv2.LINE_AA)
                cv2.line(mask, p3, p4, 240, 4, cv2.LINE_AA)

        # Brazo articulado 3D estilizado desde la base hasta ee_target
        base_pt = (ROBOT_BASE_POS[0], ROBOT_BASE_POS[1], 0.01)
        shoulder_pt = (ROBOT_BASE_POS[0], ROBOT_BASE_POS[1], 0.16)
        elbow_pt = (
            0.5 * (shoulder_pt[0] + ee_target[0]),
            0.5 * (shoulder_pt[1] + ee_target[1]) + 0.03,
            max(shoulder_pt[2], ee_target[2]) + 0.09,
        )
        wrist_pt = (ee_target[0], ee_target[1], ee_target[2] + 0.045)
        ee_pt = (ee_target[0], ee_target[1], ee_target[2])

        pts_2d = [proj(pt) for pt in (base_pt, shoulder_pt, elbow_pt, wrist_pt, ee_pt)]
        for a2, b2 in zip(pts_2d[:-1], pts_2d[1:]):
            cv2.line(canvas, a2, b2, (235, 240, 245), 11, cv2.LINE_AA)
            cv2.line(mask, a2, b2, 245, 11, cv2.LINE_AA)
            cv2.line(canvas, a2, b2, (95, 105, 125), 5, cv2.LINE_AA)
        for p2 in pts_2d:
            cv2.circle(canvas, p2, 7, (246, 92, 139), -1, cv2.LINE_AA)
            cv2.circle(mask, p2, 7, 250, -1, cv2.LINE_AA)

        if carried_pos is not None and current_move is not None:
            cp = proj(carried_pos)
            col_c = (250, 150, 20) if current_move[2] == CIRCLE else (75, 60, 245)
            cv2.circle(canvas, cp, 9, col_c, -1, cv2.LINE_AA)
            cv2.circle(mask, cp, 9, 250, -1, cv2.LINE_AA)

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        return rgb, mask.astype(np.float32) / 255.0

    def composite_onto_frame(
        self,
        frame_bgr: np.ndarray,
        board_quad: np.ndarray,
        x_lines: Optional[List[int]] = None,
        y_lines: Optional[List[int]] = None,
        warp_size: Optional[int] = None,
    ) -> np.ndarray:
        """
        Compone el marco AR del tablero, el pulso en la celda destino y la capa 3D
        del Robot VR sobre el frame BGR actual.
        """
        fh, fw = frame_bgr.shape[:2]
        out = frame_bgr.copy()

        with self._lock:
            rgb = self._rendered_rgb
            alpha = self._rendered_alpha
            rsize = self._rendered_size
            prog = VRProgress(
                placed=self._progress.placed,
                total=self._progress.total,
                completed=self._progress.completed,
                current_move=self._progress.current_move,
                label=self._progress.label,
                using_pybullet=self._progress.using_pybullet,
            )
            n = self._grid_size

        dst = _order_quad_points(board_quad)

        # Resaltar celda destino actual directamente sobre el tablero real
        if not prog.completed and prog.current_move is not None:
            tr, tc, tsym = prog.current_move
            size = warp_size if warp_size is not None else max(600, n * 100)
            xs = (
                [int(v) for v in x_lines]
                if x_lines is not None and len(x_lines) == n + 1
                else [int(round(k * (size - 1) / float(n))) for k in range(n + 1)]
            )
            ys = (
                [int(v) for v in y_lines]
                if y_lines is not None and len(y_lines) == n + 1
                else [int(round(k * (size - 1) / float(n))) for k in range(n + 1)]
            )
            if 0 <= tr < n and 0 <= tc < n:
                x0, x1 = xs[tc], xs[tc + 1]
                y0, y1 = ys[tr], ys[tr + 1]
                cell_ov = np.zeros((size, size, 3), dtype=np.uint8)
                cell_al = np.zeros((size, size), dtype=np.uint8)
                glow_col = (246, 130, 180) if tsym == CIRCLE else (160, 105, 245)
                cv2.rectangle(cell_ov, (x0 + 2, y0 + 2), (x1 - 2, y1 - 2), glow_col, -1)
                cv2.rectangle(cell_al, (x0 + 2, y0 + 2), (x1 - 2, y1 - 2), 68, -1)
                cv2.rectangle(cell_ov, (x0 + 2, y0 + 2), (x1 - 2, y1 - 2), (255, 220, 245), 3)
                cv2.rectangle(cell_al, (x0 + 2, y0 + 2), (x1 - 2, y1 - 2), 210, 3)

                src = np.array([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]], dtype=np.float32)
                M = cv2.getPerspectiveTransform(src, dst)
                w_ov = cv2.warpPerspective(cell_ov, M, (fw, fh), flags=cv2.INTER_LINEAR)
                w_al = (cv2.warpPerspective(cell_al, M, (fw, fh), flags=cv2.INTER_LINEAR).astype(np.float32) / 255.0)[:, :, None]
                out = np.clip(out.astype(np.float32) * (1.0 - w_al) + w_ov.astype(np.float32) * w_al, 0, 255).astype(np.uint8)

        # Marco violeta AR en las esquinas (debajo del robot para oclusión realista)
        color_vr = (246, 92, 139)
        draw_ar_quad_frame(
            out,
            dst,
            color=color_vr,
            label=None,
            bg_color=(32, 18, 48),
        )

        # Composición alpha del robot 3D y piezas
        if rgb is not None and alpha is not None and rsize == (fw, fh):
            fg_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            a_f = alpha[:, :, None]
            out = np.clip(
                out.astype(np.float32) * (1.0 - a_f) + fg_bgr.astype(np.float32) * a_f,
                0,
                255,
            ).astype(np.uint8)

        # Etiqueta HUD encima del render 3D para que el brazo nunca tape el contador
        badge = (
            f"ROBOT VR {n}x{n} | COMPLETADO"
            if prog.completed
            else f"ROBOT VR {n}x{n} | {prog.placed}/{prog.total}"
        )
        (tw, th), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
        tx = int(max(10, min(fw - tw - 24, dst[0][0])))
        ty = int(max(30, dst[0][1] - 12))
        cv2.rectangle(out, (tx - 6, ty - th - 8), (tx + tw + 10, ty + 6), (32, 18, 48), -1)
        cv2.rectangle(out, (tx - 6, ty - th - 8), (tx + tw + 10, ty + 6), color_vr, 1, cv2.LINE_AA)
        cv2.putText(out, badge, (tx + 2, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.56, color_vr, 2, cv2.LINE_AA)

        return out

    def close(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        if self._worker.is_alive():
            self._worker.join(timeout=2.0)
