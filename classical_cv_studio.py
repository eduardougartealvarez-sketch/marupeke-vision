"""
Herramientas y visualizaciones 100% de Visión por Computador Clásica para Marupeke:
  - Telemetría óptica en tiempo real (enfoque Laplaciano, uniformidad 2D, inclinación PnP 3D).
  - Tríada de ejes 3D (XYZ) proyectada + vectores de flujo óptico Lucas-Kanade.
  - Detector visual de infracciones (3 símbolos iguales consecutivos).
  - Tutor AR paso a paso con explicaciones lógicas y resaltado de tripletes en perspectiva.
  - Inspector CV 2x2: Pose/Flujo | Canny+Adaptativo | Homografía+Perfiles 1D | Mapa de Confianza.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from marupeke_solver import BLOCK, CIRCLE, CROSS, EMPTY, MoveExplanation
from marupeke_vision import VisionResult, _order_quad_points, draw_ar_quad_frame
from vr_robot_ar import estimate_board_pose


@dataclass
class OpticalTelemetry:
    sharpness: float
    sharpness_label: str
    illum_uniformity: float
    illum_label: str
    mean_confidence: float
    grid_score: float
    tilt_deg: float


def compute_optical_metrics(
    vision: Optional[VisionResult],
    board_quad: Optional[np.ndarray],
    frame_shape: Tuple[int, ...],
) -> Optional[OpticalTelemetry]:
    """Calcula métricas ópticas y geométricas clásicas para el tablero actual."""
    if vision is None:
        return None

    sharp = float(vision.sharpness)
    if sharp >= 90.0:
        sharp_lbl = "Nítido"
    elif sharp >= 35.0:
        sharp_lbl = "Aceptable"
    else:
        sharp_lbl = "Borroso"

    illum = float(vision.illum_uniformity)
    if illum >= 0.78:
        illum_lbl = "Uniforme"
    elif illum >= 0.55:
        illum_lbl = "Sombra leve"
    else:
        illum_lbl = "Sombra fuerte"

    confs = [c for row in vision.confidences for c in row]
    mean_conf = (sum(confs) / float(max(1, len(confs)))) * 100.0

    tilt_deg = 0.0
    fh, fw = frame_shape[:2]
    quad_use = board_quad if board_quad is not None else vision.board_quad
    pose = estimate_board_pose(quad_use, fw, fh)
    if pose is not None:
        rvec = pose[0]
        R, _ = cv2.Rodrigues(rvec)
        cos_tilt = min(1.0, abs(float(R[2, 2])))
        tilt_deg = math.degrees(math.acos(cos_tilt))

    return OpticalTelemetry(
        sharpness=sharp,
        sharpness_label=sharp_lbl,
        illum_uniformity=illum,
        illum_label=illum_lbl,
        mean_confidence=mean_conf,
        grid_score=float(vision.grid_score),
        tilt_deg=tilt_deg,
    )


def _grid_lines_for_warp(
    n: int,
    size: int,
    x_lines: Optional[List[int]],
    y_lines: Optional[List[int]],
) -> Tuple[List[int], List[int]]:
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
    return xs, ys


def _draw_symbol_in_cell(
    overlay: np.ndarray,
    alpha: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    sym: str,
    fill_tint: Optional[Tuple[int, int, int]] = None,
    fill_alpha: int = 42,
    color_override: Optional[Tuple[int, int, int]] = None,
) -> None:
    cx = (x0 + x1) // 2
    cy = (y0 + y1) // 2
    min_dim = max(8, min(x1 - x0, y1 - y0))
    rad = max(6, int(round(min_dim * 0.28)))
    thick = max(2, int(round(min_dim * 0.085)))
    halo_thick = thick + max(2, thick // 2 + 1)

    pad = max(2, min_dim // 14)
    if fill_tint is not None and x1 - pad > x0 + pad and y1 - pad > y0 + pad:
        cv2.rectangle(overlay, (x0 + pad, y0 + pad), (x1 - pad, y1 - pad), fill_tint, -1)
        cv2.rectangle(alpha, (x0 + pad, y0 + pad), (x1 - pad, y1 - pad), fill_alpha, -1)

    if sym == CIRCLE:
        color = color_override or (245, 145, 25)
        cv2.circle(overlay, (cx, cy), rad, (255, 255, 255), halo_thick, cv2.LINE_AA)
        cv2.circle(alpha, (cx, cy), rad, 235, halo_thick, cv2.LINE_AA)
        cv2.circle(overlay, (cx, cy), rad, color, thick, cv2.LINE_AA)
        cv2.circle(alpha, (cx, cy), rad, 245, thick, cv2.LINE_AA)
    elif sym == CROSS:
        color = color_override or (45, 55, 245)
        p1, p2 = (cx - rad, cy - rad), (cx + rad, cy + rad)
        p3, p4 = (cx + rad, cy - rad), (cx - rad, cy + rad)
        for a_pt, b_pt in ((p1, p2), (p3, p4)):
            cv2.line(overlay, a_pt, b_pt, (255, 255, 255), halo_thick, cv2.LINE_AA)
            cv2.line(alpha, a_pt, b_pt, 235, halo_thick, cv2.LINE_AA)
            cv2.line(overlay, a_pt, b_pt, color, thick, cv2.LINE_AA)
            cv2.line(alpha, a_pt, b_pt, 245, thick, cv2.LINE_AA)


def draw_3d_axes_and_flow(
    frame_bgr: np.ndarray,
    board_quad: np.ndarray,
    flow_prev: Optional[np.ndarray] = None,
    flow_curr: Optional[np.ndarray] = None,
    axis_len: float = 0.095,
) -> np.ndarray:
    """
    Proyecta una tríada de ejes 3D (X rojo, Y verde, Z cian saliendo del tablero)
    y los puntos/vectores de flujo óptico Lucas-Kanade sobre la imagen.
    """
    out = frame_bgr.copy()
    fh, fw = out.shape[:2]

    # Flujo óptico y esquinas Shi-Tomasi
    if flow_curr is not None and len(flow_curr) > 0:
        curr_pts = flow_curr.reshape(-1, 2)
        has_prev = flow_prev is not None and flow_prev.shape == flow_curr.shape
        prev_pts = flow_prev.reshape(-1, 2) if has_prev else None
        for idx, pt in enumerate(curr_pts):
            x_c, y_c = int(round(pt[0])), int(round(pt[1]))
            if not (0 <= x_c < fw and 0 <= y_c < fh):
                continue
            if prev_pts is not None:
                dx = float(pt[0] - prev_pts[idx][0])
                dy = float(pt[1] - prev_pts[idx][1])
                if math.hypot(dx, dy) > 0.6:
                    x_tip = int(round(pt[0] + dx * 2.5))
                    y_tip = int(round(pt[1] + dy * 2.5))
                    cv2.arrowedLine(out, (x_c, y_c), (x_tip, y_tip), (255, 235, 90), 2, cv2.LINE_AA, tipLength=0.35)
            cv2.circle(out, (x_c, y_c), 3, (245, 210, 50), -1, cv2.LINE_AA)

    pose = estimate_board_pose(board_quad, fw, fh)
    if pose is None:
        return out

    rvec, tvec, K, _, _ = pose
    dist = np.zeros((4, 1), dtype=np.float64)
    pts_3d = np.array(
        [
            [0.0, 0.0, 0.0],
            [axis_len, 0.0, 0.0],
            [0.0, axis_len, 0.0],
            [0.0, 0.0, axis_len],
        ],
        dtype=np.float32,
    )
    proj, _ = cv2.projectPoints(pts_3d, rvec, tvec, K, dist)
    p_pts = [(int(round(pt[0, 0])), int(round(pt[0, 1]))) for pt in proj]
    origin = p_pts[0]

    axes_spec = [
        (p_pts[1], (68, 68, 248), "X"),
        (p_pts[2], (94, 214, 74), "Y"),
        (p_pts[3], (248, 214, 56), "Z"),
    ]
    for tip, col, lbl in axes_spec:
        cv2.arrowedLine(out, origin, tip, (12, 16, 24), 5, cv2.LINE_AA, tipLength=0.22)
        cv2.arrowedLine(out, origin, tip, col, 3, cv2.LINE_AA, tipLength=0.22)
        lx = max(12, min(fw - 24, tip[0] + 6))
        ly = max(20, min(fh - 10, tip[1] - 4))
        cv2.putText(out, lbl, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (10, 14, 20), 4, cv2.LINE_AA)
        cv2.putText(out, lbl, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.60, col, 2, cv2.LINE_AA)

    cv2.circle(out, origin, 5, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(out, origin, 3, (30, 35, 45), -1, cv2.LINE_AA)
    return out


def draw_violation_overlay(
    frame_bgr: np.ndarray,
    board_quad: np.ndarray,
    violations: List[Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int], str]],
    n: int,
    x_lines: Optional[List[int]] = None,
    y_lines: Optional[List[int]] = None,
    warp_size: Optional[int] = None,
) -> np.ndarray:
    """Resalta en rojo las secuencias de 3 símbolos iguales consecutivos sobre el tablero."""
    if not violations:
        return frame_bgr

    size = warp_size if warp_size is not None else max(600, n * 100)
    fh, fw = frame_bgr.shape[:2]
    xs, ys = _grid_lines_for_warp(n, size, x_lines, y_lines)

    overlay = np.zeros((size, size, 3), dtype=np.uint8)
    alpha = np.zeros((size, size), dtype=np.uint8)

    for p0, p1, p2, _sym in violations:
        centers = []
        for r, c in (p0, p1, p2):
            if 0 <= r < n and 0 <= c < n:
                x0, x1 = xs[c], xs[c + 1]
                y0, y1 = ys[r], ys[r + 1]
                cv2.rectangle(overlay, (x0 + 3, y0 + 3), (x1 - 3, y1 - 3), (55, 55, 240), -1)
                cv2.rectangle(alpha, (x0 + 3, y0 + 3), (x1 - 3, y1 - 3), 85, -1)
                cv2.rectangle(overlay, (x0 + 3, y0 + 3), (x1 - 3, y1 - 3), (95, 95, 255), 4)
                cv2.rectangle(alpha, (x0 + 3, y0 + 3), (x1 - 3, y1 - 3), 235, 4)
                centers.append(((x0 + x1) // 2, (y0 + y1) // 2))
        if len(centers) == 3:
            cv2.line(overlay, centers[0], centers[2], (255, 255, 255), 8, cv2.LINE_AA)
            cv2.line(alpha, centers[0], centers[2], 220, 8, cv2.LINE_AA)
            cv2.line(overlay, centers[0], centers[2], (60, 60, 250), 4, cv2.LINE_AA)
            cv2.line(alpha, centers[0], centers[2], 245, 4, cv2.LINE_AA)

    src = np.array([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]], dtype=np.float32)
    dst = _order_quad_points(board_quad)
    M = cv2.getPerspectiveTransform(src, dst)

    w_ov = cv2.warpPerspective(overlay, M, (fw, fh), flags=cv2.INTER_LINEAR)
    w_al = (cv2.warpPerspective(alpha, M, (fw, fh), flags=cv2.INTER_LINEAR).astype(np.float32) / 255.0)[:, :, None]
    out = np.clip(frame_bgr.astype(np.float32) * (1.0 - w_al) + w_ov.astype(np.float32) * w_al, 0, 255).astype(np.uint8)

    draw_ar_quad_frame(
        out,
        dst,
        color=(68, 68, 248),
        label=f"ERROR {n}x{n}: 3 EN RAYA!",
        bg_color=(45, 16, 20),
    )
    return out


def render_tutor_step_overlay(
    frame_bgr: np.ndarray,
    board_quad: np.ndarray,
    initial_board: List[List[str]],
    move_order: List[Tuple[int, int, str]],
    explanations: List[MoveExplanation],
    step_idx: int,
    x_lines: Optional[List[int]] = None,
    y_lines: Optional[List[int]] = None,
    warp_size: Optional[int] = None,
) -> np.ndarray:
    """
    Renderiza en perspectiva el modo Tutor Paso a Paso (Pistas AR):
      - Muestra los pasos ya revelados (`0 .. step_idx - 1`).
      - Resalta el triplete causal y la celda deducida del paso actual `step_idx`.
    """
    n = len(initial_board)
    total = len(move_order)
    size = warp_size if warp_size is not None else max(600, n * 100)
    fh, fw = frame_bgr.shape[:2]
    xs, ys = _grid_lines_for_warp(n, size, x_lines, y_lines)

    overlay = np.zeros((size, size, 3), dtype=np.uint8)
    alpha = np.zeros((size, size), dtype=np.uint8)

    for x in xs:
        cv2.line(overlay, (x, 0), (x, size - 1), (80, 200, 255), 1, cv2.LINE_AA)
        cv2.line(alpha, (x, 0), (x, size - 1), 65, 1, cv2.LINE_AA)
    for y in ys:
        cv2.line(overlay, (0, y), (size - 1, y), (80, 200, 255), 1, cv2.LINE_AA)
        cv2.line(alpha, (0, y), (size - 1, y), 65, 1, cv2.LINE_AA)

    revealed_count = max(0, min(step_idx, total))
    for k in range(revealed_count):
        r, c, sym = move_order[k]
        if 0 <= r < n and 0 <= c < n and initial_board[r][c] == EMPTY:
            tint = (255, 225, 195) if sym == CIRCLE else (210, 210, 255)
            _draw_symbol_in_cell(overlay, alpha, xs[c], ys[r], xs[c + 1], ys[r + 1], sym, fill_tint=tint, fill_alpha=32)

    completed = step_idx >= total
    if not completed and 0 <= step_idx < total:
        tr, tc, tsym = move_order[step_idx]
        exp = explanations[step_idx] if step_idx < len(explanations) else None

        # Resaltar triplete lógico que fuerza la deducción
        if exp is not None and exp.triplet is not None:
            centers: List[Tuple[int, int]] = []
            for pr, pc in exp.triplet:
                if 0 <= pr < n and 0 <= pc < n:
                    px0, px1 = xs[pc], xs[pc + 1]
                    py0, py1 = ys[pr], ys[pr + 1]
                    centers.append(((px0 + px1) // 2, (py0 + py1) // 2))
                    if (pr, pc) != (tr, tc):
                        cv2.rectangle(overlay, (px0 + 4, py0 + 4), (px1 - 4, py1 - 4), (40, 175, 250), -1)
                        cv2.rectangle(alpha, (px0 + 4, py0 + 4), (px1 - 4, py1 - 4), 50, -1)
                        cv2.rectangle(overlay, (px0 + 4, py0 + 4), (px1 - 4, py1 - 4), (70, 205, 255), 3)
                        cv2.rectangle(alpha, (px0 + 4, py0 + 4), (px1 - 4, py1 - 4), 215, 3)
            if len(centers) == 3:
                cv2.line(overlay, centers[0], centers[2], (70, 215, 255), 6, cv2.LINE_AA)
                cv2.line(alpha, centers[0], centers[2], 180, 6, cv2.LINE_AA)

        if 0 <= tr < n and 0 <= tc < n:
            x0, x1 = xs[tc], xs[tc + 1]
            y0, y1 = ys[tr], ys[tr + 1]
            _draw_symbol_in_cell(
                overlay,
                alpha,
                x0,
                y0,
                x1,
                y1,
                tsym,
                fill_tint=(65, 210, 255),
                fill_alpha=75,
            )
            cv2.rectangle(overlay, (x0 + 2, y0 + 2), (x1 - 2, y1 - 2), (255, 245, 190), 4)
            cv2.rectangle(alpha, (x0 + 2, y0 + 2), (x1 - 2, y1 - 2), 245, 4)

    src = np.array([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]], dtype=np.float32)
    dst = _order_quad_points(board_quad)
    M = cv2.getPerspectiveTransform(src, dst)

    w_ov = cv2.warpPerspective(overlay, M, (fw, fh), flags=cv2.INTER_LINEAR)
    w_al = (cv2.warpPerspective(alpha, M, (fw, fh), flags=cv2.INTER_LINEAR).astype(np.float32) / 255.0)[:, :, None]
    out = np.clip(frame_bgr.astype(np.float32) * (1.0 - w_al) + w_ov.astype(np.float32) * w_al, 0, 255).astype(np.uint8)

    badge = (
        f"TUTOR AR {n}x{n} | COMPLETADO"
        if completed
        else f"TUTOR AR {n}x{n} | PASO {step_idx + 1}/{total}"
    )
    draw_ar_quad_frame(
        out,
        dst,
        color=(36, 191, 251),
        label=badge,
        bg_color=(36, 26, 12),
    )
    return out


def _add_panel_header(panel: np.ndarray, title: str, accent_bgr: Tuple[int, int, int]) -> np.ndarray:
    ph, pw = panel.shape[:2]
    hdr_h = 24
    out = panel.copy()
    cv2.rectangle(out, (0, 0), (pw, hdr_h), (15, 20, 32), -1)
    cv2.rectangle(out, (0, 0), (4, hdr_h), accent_bgr, -1)
    cv2.line(out, (0, hdr_h), (pw, hdr_h), (42, 54, 78), 1)
    cv2.putText(out, title, (10, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 240, 248), 1, cv2.LINE_AA)
    return out


def _render_profiles_panel(vision: VisionResult, pw: int, ph: int) -> np.ndarray:
    """Panel 3: tablero normalizado en iluminación + líneas refinadas + perfiles 1D."""
    panel = np.full((ph, pw, 3), (12, 16, 26), dtype=np.uint8)
    hdr_h = 26
    pad = 8
    prof_band = 38

    avail_w = max(64, pw - 2 * pad - prof_band - 6)
    avail_h = max(64, ph - hdr_h - 2 * pad - prof_band - 6)
    sq = min(avail_w, avail_h)

    src_img = vision.norm_bgr if vision.norm_bgr is not None else vision.warped_bgr
    sh = max(1, src_img.shape[0])
    board_img = cv2.resize(src_img, (sq, sq), interpolation=cv2.INTER_AREA)

    # Dibujar líneas de cuadrícula refinadas en esmeralda
    scale_x = sq / float(sh)
    scale_y = sq / float(sh)
    for x in vision.x_lines:
        px = max(0, min(sq - 1, int(round(x * scale_x))))
        cv2.line(board_img, (px, 0), (px, sq - 1), (110, 225, 130), 1)
    for y in vision.y_lines:
        py = max(0, min(sq - 1, int(round(y * scale_y))))
        cv2.line(board_img, (0, py), (sq - 1, py), (110, 225, 130), 1)

    ox = max(pad, (pw - (sq + prof_band + 6)) // 2)
    oy = hdr_h + max(4, (ph - hdr_h - (sq + prof_band + 6)) // 2)
    panel[oy : oy + sq, ox : ox + sq] = board_img
    cv2.rectangle(panel, (ox, oy), (ox + sq, oy + sq), (55, 72, 100), 1)

    # Perfil vertical (v_profile) debajo del tablero
    if vision.v_profile is not None and len(vision.v_profile) > 2:
        vp = vision.v_profile
        vx_box_y0 = oy + sq + 5
        vx_box_y1 = vx_box_y0 + prof_band - 4
        cv2.rectangle(panel, (ox, vx_box_y0), (ox + sq, vx_box_y1), (18, 25, 38), -1)
        pts_v = []
        vmax = max(1.0, float(np.max(vp)))
        for x_px in range(sq):
            idx = min(len(vp) - 1, int(round(x_px * (len(vp) - 1) / float(max(1, sq - 1)))))
            val = float(vp[idx]) / vmax
            y_px = int(round(vx_box_y1 - 3 - val * (prof_band - 10)))
            pts_v.append((ox + x_px, y_px))
        if len(pts_v) >= 2:
            cv2.polylines(panel, [np.array(pts_v, dtype=np.int32)], False, (80, 235, 155), 1, cv2.LINE_AA)

    # Perfil horizontal (h_profile) a la derecha del tablero
    if vision.h_profile is not None and len(vision.h_profile) > 2:
        hp = vision.h_profile
        hx_box_x0 = ox + sq + 5
        hx_box_x1 = hx_box_x0 + prof_band - 4
        cv2.rectangle(panel, (hx_box_x0, oy), (hx_box_x1, oy + sq), (18, 25, 38), -1)
        pts_h = []
        hmax = max(1.0, float(np.max(hp)))
        for y_px in range(sq):
            idx = min(len(hp) - 1, int(round(y_px * (len(hp) - 1) / float(max(1, sq - 1)))))
            val = float(hp[idx]) / hmax
            x_px = int(round(hx_box_x0 + 3 + val * (prof_band - 10)))
            pts_h.append((x_px, oy + y_px))
        if len(pts_h) >= 2:
            cv2.polylines(panel, [np.array(pts_h, dtype=np.int32)], False, (245, 200, 75), 1, cv2.LINE_AA)

    return _add_panel_header(panel, "3. Homografia + Luz 2D + Perfiles 1D", (129, 185, 16))


def _render_confidence_panel(
    vision: Optional[VisionResult],
    telemetry: Optional[OpticalTelemetry],
    frame_gray: np.ndarray,
    pw: int,
    ph: int,
) -> np.ndarray:
    """Panel 4: mapa de calor de confianza geométrica por celda y métricas ópticas."""
    panel = np.full((ph, pw, 3), (12, 16, 26), dtype=np.uint8)
    hdr_h = 26

    if vision is None:
        lap_var = float(cv2.Laplacian(frame_gray, cv2.CV_64F).var())
        cv2.putText(panel, "Esperando tablero...", (pw // 2 - 86, ph // 2 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 135, 160), 1, cv2.LINE_AA)
        cv2.putText(panel, f"Enfoque escena: {lap_var:.0f}", (pw // 2 - 82, ph // 2 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (90, 190, 240), 1, cv2.LINE_AA)
        return _add_panel_header(panel, "4. Confianza Geometrica y Metricas", (246, 92, 139))

    n = vision.grid_size
    footer_h = 38
    sq = max(48, min(pw - 24, ph - hdr_h - footer_h - 12))
    ox = (pw - sq) // 2
    oy = hdr_h + max(4, (ph - hdr_h - footer_h - sq) // 2)
    step = sq / float(n)

    for r in range(n):
        for c in range(n):
            x0 = int(round(ox + c * step))
            x1 = int(round(ox + (c + 1) * step))
            y0 = int(round(oy + r * step))
            y1 = int(round(oy + (r + 1) * step))
            sym = vision.board[r][c]
            conf = float(vision.confidences[r][c])

            if sym == EMPTY:
                bg = (24, 34, 52) if conf >= 0.75 else (48, 42, 24)
            elif conf >= 0.75:
                bg = (22, 68, 46)
            elif conf >= 0.45:
                bg = (24, 60, 82)
            else:
                bg = (32, 28, 92)

            cv2.rectangle(panel, (x0, y0), (x1, y1), bg, -1)
            cv2.rectangle(panel, (x0, y0), (x1, y1), (55, 70, 95), 1)
            lbl = "#" if sym == BLOCK else ("." if sym == EMPTY else sym)
            fg = (240, 245, 255) if sym != EMPTY else (120, 140, 170)
            cx = x0 + max(3, int((x1 - x0) * 0.28))
            cy = y0 + max(12, int((y1 - y0) * 0.68))
            fscale = 0.45 if n <= 7 else 0.35
            cv2.putText(panel, lbl, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, fscale, fg, 1, cv2.LINE_AA)

    if telemetry is not None:
        m_txt = (
            f"Score {telemetry.grid_score:.2f} | "
            f"Luz {telemetry.illum_label} | "
            f"Tilt {telemetry.tilt_deg:.0f}deg | "
            f"Conf {telemetry.mean_confidence:.0f}%"
        )
        cv2.putText(panel, m_txt, (10, ph - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (205, 218, 240), 1, cv2.LINE_AA)

    return _add_panel_header(panel, "4. Confianza Geometrica y Metricas", (246, 92, 139))


def render_cv_inspector_mosaic(
    frame_bgr: np.ndarray,
    vision: Optional[VisionResult],
    board_quad: Optional[np.ndarray],
    flow_prev: Optional[np.ndarray],
    flow_curr: Optional[np.ndarray],
    telemetry: Optional[OpticalTelemetry],
) -> np.ndarray:
    """
    Renderiza un mosaico 2x2 de laboratorio de visión por computador clásica
    manteniendo las dimensiones exactas del frame de entrada.
    """
    fh, fw = frame_bgr.shape[:2]
    hw = max(160, fw // 2)
    hh = max(120, fh // 2)

    # Panel 1 (TL): Pose 3D + Flujo Óptico (si no hay tablero, frame limpio)
    p1_src = frame_bgr.copy()
    if board_quad is not None and vision is not None:
        draw_ar_quad_frame(p1_src, board_quad, color=(248, 214, 56), label=f"AUTO {vision.grid_size}x{vision.grid_size}", bg_color=(16, 22, 34))
        p1_src = draw_3d_axes_and_flow(p1_src, board_quad, flow_prev=flow_prev, flow_curr=flow_curr)
    p1 = cv2.resize(p1_src, (hw, hh), interpolation=cv2.INTER_AREA)
    p1 = _add_panel_header(p1, "1. Pose 3D (PnP) + Flujo Optico", (248, 214, 56))

    # Panel 2 (TR): Segmentación clásica (Canny + Umbral Adaptativo)
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    block = max(15, (min(fh, fw) // 22) | 1)
    adap = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, 7)
    edges = cv2.Canny(blur, 45, 140)
    seg_vis = np.full((fh, fw, 3), (11, 15, 25), dtype=np.uint8)
    seg_vis[adap > 0] = (32, 95, 55)
    seg_vis[edges > 0] = (245, 220, 70)
    if board_quad is not None:
        q_i32 = _order_quad_points(board_quad).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(seg_vis, [q_i32], True, (80, 240, 140), 3, cv2.LINE_AA)
    p2 = cv2.resize(seg_vis, (hw, hh), interpolation=cv2.INTER_AREA)
    p2 = _add_panel_header(p2, "2. Segmentacion (Canny + Adaptativo)", (245, 220, 70))

    # Panel 3 (BL): Homografía + Normalización 2D + Perfiles 1D
    if vision is not None:
        p3 = _render_profiles_panel(vision, hw, hh)
    else:
        p3 = np.full((hh, hw, 3), (12, 16, 26), dtype=np.uint8)
        cv2.putText(p3, "Sin tablero detectado", (hw // 2 - 88, hh // 2 + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (120, 135, 160), 1, cv2.LINE_AA)
        p3 = _add_panel_header(p3, "3. Homografia + Luz 2D + Perfiles 1D", (129, 185, 16))

    # Panel 4 (BR): Confianza geométrica y métricas
    p4 = _render_confidence_panel(vision, telemetry, gray, hw, hh)

    top_row = np.hstack([p1, p2])
    bot_row = np.hstack([p3, p4])
    mosaic = np.vstack([top_row, bot_row])

    # Líneas divisoras limpias y ajuste exacto a (fw, fh)
    cv2.line(mosaic, (hw, 0), (hw, mosaic.shape[0] - 1), (48, 60, 88), 2)
    cv2.line(mosaic, (0, hh), (mosaic.shape[1] - 1, hh), (48, 60, 88), 2)
    if mosaic.shape[1] != fw or mosaic.shape[0] != fh:
        mosaic = cv2.resize(mosaic, (fw, fh), interpolation=cv2.INTER_LINEAR)
    return mosaic
