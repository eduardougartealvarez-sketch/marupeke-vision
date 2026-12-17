"""
Módulo de visión por computador para detectar y leer un tablero Marupeke sin resolver
a partir de una foto o captura de pantalla.

Pipeline:
  1. Detección del contorno cuadrilátero del tablero y rectificación de perspectiva.
  2. Detección automática (o guiada) del tamaño de la cuadrícula N x N y refinamiento
     de las líneas interiores del tablero.
  3. Normalización de iluminación 2D (corrige sombras y gradientes sin borrar bloques '#').
  4. Clasificación robusta de cada celda en: '#' (bloque negro), 'O' (círculo),
     'X' (cruz) o '.' (vacía) mediante múltiples descriptores geométricos + plantillas.
  5. Exportación de imagen de depuración con el tablero detectado y la solución.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from marupeke_solver import BLOCK, CIRCLE, CROSS, EMPTY, format_board

CAMERA_GRID_CANDIDATES: Tuple[int, ...] = (6, 7, 8, 9, 10)


@dataclass
class CellClassification:
    symbol: str
    confidence: float
    features: Dict[str, float]


@dataclass
class VisionResult:
    board: List[List[str]]
    grid_size: int
    confidences: List[List[float]]
    original_image: np.ndarray
    board_quad: np.ndarray  # shape (4, 2) en coordenadas de original_image
    warped_bgr: np.ndarray
    x_lines: List[int]
    y_lines: List[int]
    grid_score: float = 0.0
    norm_bgr: Optional[np.ndarray] = None
    h_profile: Optional[np.ndarray] = None
    v_profile: Optional[np.ndarray] = None
    sharpness: float = 0.0
    illum_uniformity: float = 1.0


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Ordena 4 puntos en sentido horario: [top-left, top-right, bottom-right, bottom-left]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    rect = np.zeros((4, 2), dtype=np.float32)
    rect[0] = pts[np.argmin(s)]      # top-left
    rect[2] = pts[np.argmax(s)]      # bottom-right
    rect[1] = pts[np.argmin(diff)]   # top-right
    rect[3] = pts[np.argmax(diff)]   # bottom-left
    return rect


def _warp_from_quad(image: np.ndarray, quad: np.ndarray, size: int) -> np.ndarray:
    """Aplica transformación de perspectiva para obtener un tablero cuadrado size x size."""
    src = _order_quad_points(quad)
    dst = np.array(
        [[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(image, M, (size, size), flags=cv2.INTER_CUBIC)


def _compute_line_profiles_with_strength(
    warped_gray: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """
    Calcula perfiles 1D de presencia de líneas horizontales (eje Y) y verticales (eje X)
    ignorando el interior uniforme de cuadrados negros sólidos, junto con el contraste bruto
    de cada eje antes de normalizar.
    """
    h, w = warped_gray.shape[:2]
    k_thin = max(7, min(19, (min(h, w) // 35) | 1))

    # Black-hat estrecho resalta líneas oscuras delgadas sin activarse en el interior de '#'
    bh_h = cv2.morphologyEx(
        warped_gray,
        cv2.MORPH_BLACKHAT,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, k_thin)),
    )
    bh_v = cv2.morphologyEx(
        warped_gray,
        cv2.MORPH_BLACKHAT,
        cv2.getStructuringElement(cv2.MORPH_RECT, (k_thin, 1)),
    )

    # Gradientes direccionales capturan los bordes de las celdas (incluyendo bordes de '#')
    blur = cv2.GaussianBlur(warped_gray, (3, 3), 0)
    gy = np.abs(cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3))
    gx = np.abs(cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3))

    # Reforzar continuidad horizontal/vertical
    h_resp = bh_h.astype(np.float32) + 0.55 * gy
    v_resp = bh_v.astype(np.float32) + 0.55 * gx

    h_raw = h_resp.mean(axis=1)
    v_raw = v_resp.mean(axis=0)

    h_raw = cv2.GaussianBlur(h_raw.reshape(-1, 1), (1, 5), 0).ravel()
    v_raw = cv2.GaussianBlur(v_raw.reshape(-1, 1), (1, 5), 0).ravel()

    raw_h_contrast = float(np.percentile(h_raw, 98) - np.percentile(h_raw, 20))
    raw_v_contrast = float(np.percentile(v_raw, 98) - np.percentile(v_raw, 20))

    h_prof = h_raw.copy()
    v_prof = v_raw.copy()
    if h_prof.max() > 1e-6:
        h_prof = (h_prof - np.percentile(h_prof, 10)) / (
            np.percentile(h_prof, 99.5) - np.percentile(h_prof, 10) + 1e-6
        )
        h_prof = np.clip(h_prof, 0.0, 1.5)
    if v_prof.max() > 1e-6:
        v_prof = (v_prof - np.percentile(v_prof, 10)) / (
            np.percentile(v_prof, 99.5) - np.percentile(v_prof, 10) + 1e-6
        )
        v_prof = np.clip(v_prof, 0.0, 1.5)

    return h_prof, v_prof, raw_h_contrast, raw_v_contrast


def _compute_line_profiles(warped_gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calcula perfiles 1D de presencia de líneas horizontales (eje Y) y verticales (eje X)
    ignorando el interior uniforme de cuadrados negros sólidos.
    """
    h_prof, v_prof, _, _ = _compute_line_profiles_with_strength(warped_gray)
    return h_prof, v_prof


def _score_grid_n_1d_detailed(profile: np.ndarray, n: int) -> Tuple[float, float]:
    """
    Evalúa qué tan bien se ajusta un perfil 1D de líneas a una cuadrícula de n divisiones.
    Devuelve (score, peak_ratio), donde peak_ratio mide la fracción de líneas interiores
    que sobresalen claramente respecto al interior de las celdas.
    """
    length = len(profile)
    step = length / float(n)
    tol = max(2, int(round(step * 0.07)))

    peaks = []
    for k in range(1, n):
        center = int(round(k * step))
        lo = max(0, center - tol)
        hi = min(length, center + tol + 1)
        peaks.append(float(np.max(profile[lo:hi])))

    mids = []
    mid_tol = max(2, int(round(step * 0.12)))
    for k in range(n):
        center = int(round((k + 0.5) * step))
        lo = max(0, center - mid_tol)
        hi = min(length, center + mid_tol + 1)
        mids.append(float(np.mean(profile[lo:hi])))

    mean_peak = float(np.mean(peaks))
    min_peak = float(np.min(peaks))
    mean_mid = float(np.mean(mids))

    strong_peaks = sum(1 for pk in peaks if pk > mean_mid + 0.20)
    peak_ratio = strong_peaks / float(max(1, len(peaks)))

    # Penaliza sub-armónicos (donde los puntos medios caen sobre líneas reales)
    # y sobre-divisiones (donde algunos picos esperados caen en mitad de celda).
    score = mean_peak + 0.45 * min_peak - 1.45 * mean_mid
    return score, peak_ratio


def _score_grid_n_1d(profile: np.ndarray, n: int) -> float:
    """Evalúa qué tan bien se ajusta un perfil 1D de líneas a una cuadrícula de n divisiones."""
    score, _ = _score_grid_n_1d_detailed(profile, n)
    return score


def _estimate_grid_size_validated(
    warped_gray: np.ndarray,
    candidates: Tuple[int, ...] = (4, 5, 6, 7, 8, 9, 10),
) -> Tuple[int, float, float, float, float]:
    """
    Estima el tamaño N del tablero cuadrado N x N y devuelve métricas de validación:
    (mejor_N, puntuacion_media, puntuacion_minima_eje, min_peak_ratio, min_raw_contrast).
    """
    h_prof, v_prof, raw_h_c, raw_v_c = _compute_line_profiles_with_strength(warped_gray)
    min_raw_contrast = min(raw_h_c, raw_v_c)

    best_n = candidates[0] if candidates else 6
    best_score = -1e9
    best_min_axis = -1e9
    best_min_peak_ratio = 0.0
    for n in candidates:
        s_h, pr_h = _score_grid_n_1d_detailed(h_prof, n)
        s_v, pr_v = _score_grid_n_1d_detailed(v_prof, n)
        score = 0.5 * (s_h + s_v)
        min_axis = min(s_h, s_v)
        min_pr = min(pr_h, pr_v)
        if score > best_score:
            best_score = score
            best_n = n
            best_min_axis = min_axis
            best_min_peak_ratio = min_pr
    return best_n, best_score, best_min_axis, best_min_peak_ratio, min_raw_contrast


def _estimate_grid_size_detailed(
    warped_gray: np.ndarray,
    candidates: Tuple[int, ...] = (4, 5, 6, 7, 8, 9, 10),
) -> Tuple[int, float, float]:
    """
    Estima el tamaño N del tablero cuadrado N x N a partir de los perfiles de líneas.
    Devuelve (mejor_N, puntuacion_media, puntuacion_minima_eje).
    """
    best_n, best_score, best_min_axis, _, _ = _estimate_grid_size_validated(warped_gray, candidates)
    return best_n, best_score, best_min_axis


def _estimate_grid_size(warped_gray: np.ndarray, candidates: Tuple[int, ...] = (4, 5, 6, 7, 8, 9, 10)) -> Tuple[int, float]:
    """Estima el tamaño N del tablero cuadrado N x N a partir de los perfiles de líneas."""
    best_n, best_score, _ = _estimate_grid_size_detailed(warped_gray, candidates)
    return best_n, best_score


def _is_valid_quad(pts: np.ndarray, min_area: float) -> bool:
    """Verifica que 4 puntos formen un cuadrilátero convexo razonable para un tablero cuadrado."""
    quad = _order_quad_points(pts)
    area = cv2.contourArea(quad)
    if area < min_area:
        return False
    if not cv2.isContourConvex(quad.astype(np.int32)):
        return False

    sides = [
        float(np.linalg.norm(quad[(i + 1) % 4] - quad[i]))
        for i in range(4)
    ]
    if min(sides) < 30.0:
        return False
    if max(sides) / min(sides) > 1.9:
        return False
    # Lados opuestos no demasiado desproporcionados
    if max(sides[0], sides[2]) / min(sides[0], sides[2]) > 1.55:
        return False
    if max(sides[1], sides[3]) / min(sides[1], sides[3]) > 1.55:
        return False
    return True


def _extract_quad_candidates(
    image_bgr: np.ndarray,
    allow_full_image: bool = True,
    min_area_frac: float = 0.04,
) -> List[np.ndarray]:
    """Extrae candidatos a cuadrilátero del tablero usando múltiples técnicas de segmentación."""
    h, w = image_bgr.shape[:2]
    img_area = float(h * w)
    pad = max(16, min(h, w) // 35)

    padded = cv2.copyMakeBorder(
        image_bgr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255)
    )
    gray = cv2.cvtColor(padded, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    block = max(15, (min(h, w) // 20) | 1)
    masks = []

    # 1. Umbral adaptativo (excelente para fotos con iluminación desigual y capturas)
    adap = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, 7
    )
    adap = cv2.morphologyEx(adap, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    masks.append((adap, cv2.RETR_TREE))

    # 2. Bordes Canny dilatados (captura bordes suaves o de color)
    edges = cv2.Canny(blur, 45, 140)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    masks.append((edges, cv2.RETR_EXTERNAL))

    # 3. Umbral Otsu invertido
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    otsu = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    masks.append((otsu, cv2.RETR_EXTERNAL))

    candidates: List[np.ndarray] = []
    min_area = min_area_frac * img_area

    for mask, mode in masks:
        contours, _ = cv2.findContours(mask, mode, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:18]
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            peri = cv2.arcLength(cnt, True)
            for eps_factor in (0.015, 0.022, 0.032, 0.045):
                approx = cv2.approxPolyDP(cnt, eps_factor * peri, True)
                if len(approx) == 4:
                    pts = approx.reshape(4, 2).astype(np.float32) - float(pad)
                    # Recortar coordenadas dentro de los límites de la imagen original
                    pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
                    pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
                    if _is_valid_quad(pts, min_area):
                        candidates.append(_order_quad_points(pts))
                    break

    # Deduplicar candidatos muy cercanos
    unique_candidates: List[np.ndarray] = []
    tol_px = 0.025 * min(h, w)
    for cand in candidates:
        if not any(np.max(np.linalg.norm(cand - u, axis=1)) < tol_px for u in unique_candidates):
            unique_candidates.append(cand)

    # Añadir la imagen completa como candidato de respaldo (por si ya viene recortada sin borde)
    if allow_full_image and 0.65 <= (w / float(h)) <= 1.55:
        full_quad = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
        if not any(np.max(np.linalg.norm(full_quad - u, axis=1)) < tol_px for u in unique_candidates):
            unique_candidates.append(full_quad)

    return unique_candidates


def detect_and_warp_board(
    image_bgr: np.ndarray,
    grid_size: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Localiza el tablero Marupeke en la imagen, elige el mejor candidato según estructura
    de cuadrícula, determina N (si grid_size is None) y devuelve (warped_bgr, quad, N).
    """
    h, w = image_bgr.shape[:2]
    img_area = float(h * w)
    candidates = _extract_quad_candidates(image_bgr)

    if not candidates:
        full_quad = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
        candidates = [full_quad]

    eval_size = 360
    best_quad = candidates[0]
    best_n = grid_size if grid_size is not None else 6
    best_total_score = -1e9

    cand_ns = (grid_size,) if grid_size is not None else (4, 5, 6, 7, 8, 9, 10)

    for quad in candidates:
        warped_small = _warp_from_quad(image_bgr, quad, eval_size)
        warped_gray = cv2.cvtColor(warped_small, cv2.COLOR_BGR2GRAY)
        n_est, grid_score = _estimate_grid_size(warped_gray, cand_ns)

        # Ligero sesgo a favor de áreas mayores para preferir el tablero entero frente a sub-bloques
        area_frac = cv2.contourArea(quad) / img_area
        total_score = grid_score + 0.18 * math.sqrt(max(area_frac, 1e-4))

        if total_score > best_total_score:
            best_total_score = total_score
            best_quad = quad
            best_n = n_est

    warp_size = max(600, best_n * 100)
    warped_bgr = _warp_from_quad(image_bgr, best_quad, warp_size)
    return warped_bgr, best_quad, best_n


def _refine_grid_lines(warped_gray: np.ndarray, n: int) -> Tuple[List[int], List[int]]:
    """Refina las N+1 coordenadas de líneas horizontales y verticales de la cuadrícula."""
    size = warped_gray.shape[0]
    h_prof, v_prof = _compute_line_profiles(warped_gray)

    def refine_1d(prof: np.ndarray) -> List[int]:
        step = size / float(n)
        tol_inner = max(3, int(round(step * 0.08)))
        tol_outer = max(2, int(round(step * 0.05)))
        baseline = float(np.median(prof))

        lines = []
        for k in range(n + 1):
            expected = int(round(k * step))
            if k == 0:
                lo, hi = 0, min(size, tol_outer + 1)
                idx = int(np.argmax(prof[lo:hi])) + lo
                lines.append(idx if prof[idx] > baseline + 0.25 else 0)
            elif k == n:
                lo, hi = max(0, size - 1 - tol_outer), size
                idx = int(np.argmax(prof[lo:hi])) + lo
                lines.append(idx if prof[idx] > baseline + 0.25 else size - 1)
            else:
                lo = max(0, expected - tol_inner)
                hi = min(size, expected + tol_inner + 1)
                idx = int(np.argmax(prof[lo:hi])) + lo
                lines.append(idx if prof[idx] > baseline + 0.15 else expected)
        return lines

    y_lines = refine_1d(h_prof)
    x_lines = refine_1d(v_prof)
    return x_lines, y_lines


def _normalize_illumination(
    warped_bgr: np.ndarray, x_lines: List[int], y_lines: List[int]
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Ajusta una superficie 2D suave al fondo claro de las celdas no bloqueadas para
    eliminar sombras y gradientes de iluminación preservando los cuadrados negros '#'.
    """
    gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    n = len(x_lines) - 1

    pts_xy = []
    vals_gray = []
    vals_bgr = []

    for r in range(n):
        y0, y1 = y_lines[r], y_lines[r + 1]
        my = max(2, int(0.15 * (y1 - y0)))
        for c in range(n):
            x0, x1 = x_lines[c], x_lines[c + 1]
            mx = max(2, int(0.15 * (x1 - x0)))
            patch_g = gray[y0 + my : y1 - my, x0 + mx : x1 - mx]
            patch_c = warped_bgr[y0 + my : y1 - my, x0 + mx : x1 - mx]
            if patch_g.size == 0:
                continue
            p85_g = float(np.percentile(patch_g, 85))
            p85_c = np.percentile(patch_c.reshape(-1, 3), 85, axis=0)
            cx = (0.5 * (x0 + x1)) / float(w)
            cy = (0.5 * (y0 + y1)) / float(h)
            pts_xy.append((cx, cy))
            vals_gray.append(p85_g)
            vals_bgr.append(p85_c)

    if len(vals_gray) < 4:
        return warped_bgr.copy(), gray.astype(np.uint8)

    pts_arr = np.array(pts_xy, dtype=np.float32)
    vg_arr = np.array(vals_gray, dtype=np.float32)
    vc_arr = np.array(vals_bgr, dtype=np.float32)

    # Identificar celdas claras (excluir cuadrados negros/grises sólidos '#')
    top_ref = float(np.percentile(vg_arr, 90))
    bright_mask = vg_arr >= max(80.0, top_ref * 0.65)
    if np.sum(bright_mask) < 4:
        order = np.argsort(vg_arr)[::-1]
        bright_mask = np.zeros_like(vg_arr, dtype=bool)
        bright_mask[order[: max(4, len(order) // 2)]] = True

    def design_matrix(xy: np.ndarray, quadratic: bool) -> np.ndarray:
        x = xy[:, 0]
        y = xy[:, 1]
        if quadratic:
            return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=1)
        return np.stack([np.ones_like(x), x, y], axis=1)

    use_quad = int(np.sum(bright_mask)) >= 10
    # Refinamiento iterativo tipo IRLS para descartar celdas grises bloqueadas
    for _ in range(2):
        A = design_matrix(pts_arr[bright_mask], use_quad)
        coef_g, _, _, _ = np.linalg.lstsq(A, vg_arr[bright_mask], rcond=None)
        pred_all = design_matrix(pts_arr, use_quad) @ coef_g
        new_mask = (pred_all - vg_arr) < 28.0
        if np.sum(new_mask) >= (10 if use_quad else 4):
            bright_mask = new_mask

    use_quad = int(np.sum(bright_mask)) >= 10
    A_fit = design_matrix(pts_arr[bright_mask], use_quad)

    # Evaluar superficie sobre toda la imagen
    gx_grid, gy_grid = np.meshgrid(
        np.linspace(0.0, 1.0, w, dtype=np.float32),
        np.linspace(0.0, 1.0, h, dtype=np.float32),
    )
    if use_quad:
        basis = [
            np.ones_like(gx_grid),
            gx_grid,
            gy_grid,
            gx_grid * gx_grid,
            gx_grid * gy_grid,
            gy_grid * gy_grid,
        ]
    else:
        basis = [np.ones_like(gx_grid), gx_grid, gy_grid]

    def eval_surface(coeffs: np.ndarray) -> np.ndarray:
        surf = np.zeros((h, w), dtype=np.float32)
        for c_val, b_mat in zip(coeffs, basis):
            surf += float(c_val) * b_mat
        return np.clip(surf, 35.0, 255.0)

    coef_g, _, _, _ = np.linalg.lstsq(A_fit, vg_arr[bright_mask], rcond=None)
    bg_gray = eval_surface(coef_g)
    norm_gray = np.clip(gray * (250.0 / bg_gray), 0, 255).astype(np.uint8)

    norm_bgr = np.zeros_like(warped_bgr, dtype=np.uint8)
    for ch in range(3):
        coef_c, _, _, _ = np.linalg.lstsq(A_fit, vc_arr[bright_mask, ch], rcond=None)
        bg_c = eval_surface(coef_c)
        norm_bgr[:, :, ch] = np.clip(
            warped_bgr[:, :, ch].astype(np.float32) * (250.0 / bg_c), 0, 255
        ).astype(np.uint8)

    return norm_bgr, norm_gray


def _build_symbol_templates(size: int = 64) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Construye plantillas canónicas de 'O' (hueco y relleno) y 'X' para correlación."""
    o_templates: List[np.ndarray] = []
    x_templates: List[np.ndarray] = []
    center = (size // 2, size // 2)
    radius = int(size * 0.36)

    for thickness in (3, 5, 7, 10):
        t_o = np.zeros((size, size), dtype=np.uint8)
        cv2.circle(t_o, center, radius, 255, thickness=thickness, lineType=cv2.LINE_AA)
        o_templates.append(t_o.astype(np.float32) / 255.0)

    # Plantilla de círculo sólido (para casos como círculos azules rellenos)
    t_o_fill = np.zeros((size, size), dtype=np.uint8)
    cv2.circle(t_o_fill, center, radius, 255, thickness=-1, lineType=cv2.LINE_AA)
    o_templates.append(t_o_fill.astype(np.float32) / 255.0)

    margin = int(size * 0.14)
    p1, p2 = (margin, margin), (size - 1 - margin, size - 1 - margin)
    p3, p4 = (size - 1 - margin, margin), (margin, size - 1 - margin)
    for thickness in (3, 5, 7, 10):
        t_x = np.zeros((size, size), dtype=np.uint8)
        cv2.line(t_x, p1, p2, 255, thickness=thickness, lineType=cv2.LINE_AA)
        cv2.line(t_x, p3, p4, 255, thickness=thickness, lineType=cv2.LINE_AA)
        x_templates.append(t_x.astype(np.float32) / 255.0)

    return o_templates, x_templates


_O_TEMPLATES, _X_TEMPLATES = _build_symbol_templates(64)


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-6:
        return 0.0
    return float(np.sum(a * b) / denom)


def _clean_foreground_mask(mask: np.ndarray) -> np.ndarray:
    """Elimina ruido puntual y restos delgados de bordes de cuadrícula pegados al margen."""
    h, w = mask.shape
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    cleaned = np.zeros_like(mask)

    for lbl in range(1, num_labels):
        area = stats[lbl, cv2.CC_STAT_AREA]
        if area < 14:
            continue
        x = stats[lbl, cv2.CC_STAT_LEFT]
        y = stats[lbl, cv2.CC_STAT_TOP]
        bw = stats[lbl, cv2.CC_STAT_WIDTH]
        bh = stats[lbl, cv2.CC_STAT_HEIGHT]
        cx, cy = centroids[lbl]

        # Descartar líneas finas residuales pegadas exclusivamente al borde de la celda
        touches_border = (x <= 1) or (y <= 1) or (x + bw >= w - 1) or (y + bh >= h - 1)
        if touches_border:
            near_edge = (cx < 6) or (cx > w - 6) or (cy < 6) or (cy > h - 6)
            thin_sliver = (min(bw, bh) <= 5) and (max(bw, bh) >= 12)
            if near_edge and thin_sliver:
                continue

        cleaned[labels == lbl] = 255

    return cleaned


def _center_and_resize_mask(mask: np.ndarray, out_size: int = 64, pad_frac: float = 0.14) -> np.ndarray:
    """Recorta el símbolo por su bounding box y lo centra manteniendo relación de aspecto."""
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return np.zeros((out_size, out_size), dtype=np.uint8)

    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    crop = mask[y0:y1, x0:x1]
    ch, cw = crop.shape

    target_inner = max(8, int(round(out_size * (1.0 - 2.0 * pad_frac))))
    scale = target_inner / float(max(ch, cw))
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    resized = (resized > 90).astype(np.uint8) * 255

    canvas = np.zeros((out_size, out_size), dtype=np.uint8)
    ox = (out_size - nw) // 2
    oy = (out_size - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas


def classify_cell(cell_bgr_norm: np.ndarray, cell_gray_norm: np.ndarray) -> CellClassification:
    """Clasifica una celda normalizada del tablero Marupeke en '#', '.', 'O' o 'X'."""
    ch, cw = cell_gray_norm.shape[:2]
    my = max(2, int(round(ch * 0.14)))
    mx = max(2, int(round(cw * 0.14)))

    inner_gray = cell_gray_norm[my : ch - my, mx : cw - mx]
    inner_bgr = cell_bgr_norm[my : ch - my, mx : cw - mx]
    if inner_gray.size == 0:
        return CellClassification(EMPTY, 0.5, {})

    inner_gray = cv2.resize(inner_gray, (80, 80), interpolation=cv2.INTER_AREA)
    inner_bgr = cv2.resize(inner_bgr, (80, 80), interpolation=cv2.INTER_AREA)

    # Canal de oscuridad efectivo: combina luminancia y mínimo canal RGB (detecta rojo/azul vivos)
    min_ch = np.min(inner_bgr, axis=2)
    eff_gray = np.minimum(inner_gray, min_ch)

    # Estadísticas globales de la celda para detectar bloques sólidos '#'
    dark_130 = float(np.mean(eff_gray < 130))
    dark_180 = float(np.mean(eff_gray < 180))
    p85_val = float(np.percentile(eff_gray, 85))
    std_val = float(np.std(eff_gray))

    corners = np.concatenate(
        [
            eff_gray[:14, :14].ravel(),
            eff_gray[:14, -14:].ravel(),
            eff_gray[-14:, :14].ravel(),
            eff_gray[-14:, -14:].ravel(),
        ]
    )
    corner_dark = float(np.mean(corners < 185))

    # 1. Comprobar cuadrado negro o sombreado sólido de celda completa ('#')
    if (dark_130 > 0.55 and corner_dark > 0.50) or (
        dark_180 > 0.72 and p85_val < 205.0 and std_val < 42.0 and corner_dark > 0.65
    ):
        conf = min(1.0, max(dark_130, dark_180))
        return CellClassification(
            BLOCK,
            conf,
            {"dark_130": dark_130, "dark_180": dark_180, "corner_dark": corner_dark},
        )

    # 2. Extraer máscara de tinta y comprobar celda vacía ('.')
    bg_est = float(np.percentile(eff_gray, 90))
    fg_est = float(np.percentile(eff_gray, 5))
    contrast = bg_est - fg_est

    if contrast < 32.0:
        return CellClassification(EMPTY, 0.98, {"contrast": contrast, "ink_ratio": 0.0})

    otsu_val, _ = cv2.threshold(eff_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    thresh = min(float(otsu_val), bg_est - 28.0, 205.0)
    thresh = max(thresh, 40.0)
    raw_mask = (eff_gray < thresh).astype(np.uint8) * 255
    mask = _clean_foreground_mask(raw_mask)

    ink_ratio = float(np.count_nonzero(mask)) / float(mask.size)
    if ink_ratio < 0.015:
        return CellClassification(EMPTY, 0.95, {"contrast": contrast, "ink_ratio": ink_ratio})

    # 3. Normalizar la geometría del símbolo en un lienzo 64x64 centrado
    norm_mask = _center_and_resize_mask(mask, out_size=64, pad_frac=0.14)
    norm_f = norm_mask.astype(np.float32) / 255.0

    # Coordenadas polares respecto al centro del símbolo
    yy, xx = np.mgrid[0:64, 0:64]
    dx = (xx - 31.5) / 23.0
    dy = (yy - 31.5) / 23.0
    rr = np.sqrt(dx * dx + dy * dy)
    theta = (np.degrees(np.arctan2(dy, dx)) + 360.0) % 360.0

    center_density = float(np.mean(norm_f[rr <= 0.24]))
    ring_density = float(np.mean(norm_f[(rr >= 0.55) & (rr <= 1.05)]))

    # Energía angular en el anillo exterior: diagonales (X) vs ejes cardinales (O)
    outer_ring = (rr >= 0.35) & (rr <= 1.12)
    diag_angles = (
        ((theta >= 25) & (theta <= 65))
        | ((theta >= 115) & (theta <= 155))
        | ((theta >= 205) & (theta <= 245))
        | ((theta >= 295) & (theta <= 335))
    )
    axis_angles = (
        (theta <= 20)
        | (theta >= 340)
        | ((theta >= 70) & (theta <= 110))
        | ((theta >= 160) & (theta <= 200))
        | ((theta >= 250) & (theta <= 290))
    )
    diag_energy = float(np.mean(norm_f[outer_ring & diag_angles]))
    axis_energy = float(np.mean(norm_f[outer_ring & axis_angles]))
    axis_diag_ratio = axis_energy / (diag_energy + 1e-5)

    # Detección de agujero interno (con ligero cierre morfológico para 'O' manuscritas)
    has_hole = False
    max_hole_ratio = 0.0
    for k_close in (1, 3, 5):
        m_test = (
            norm_mask
            if k_close == 1
            else cv2.morphologyEx(norm_mask, cv2.MORPH_CLOSE, np.ones((k_close, k_close), np.uint8))
        )
        contours, hierarchy = cv2.findContours(m_test, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is not None and len(contours) > 0:
            hier = hierarchy[0]
            # Contorno exterior de mayor área
            outer_indices = [i for i in range(len(contours)) if hier[i][3] == -1]
            if outer_indices:
                main_idx = max(outer_indices, key=lambda i: cv2.contourArea(contours[i]))
                main_area = max(cv2.contourArea(contours[main_idx]), 1.0)
                child = hier[main_idx][2]
                while child != -1:
                    h_area = cv2.contourArea(contours[child])
                    ratio = h_area / main_area
                    if ratio > 0.11:
                        M_h = cv2.moments(contours[child])
                        if M_h["m00"] > 0:
                            hcx = M_h["m10"] / M_h["m00"]
                            hcy = M_h["m01"] / M_h["m00"]
                            if math.hypot(hcx - 31.5, hcy - 31.5) < 12.0:
                                has_hole = True
                                max_hole_ratio = max(max_hole_ratio, float(ratio))
                    child = hier[child][0]
        if has_hole:
            break

    # Silueta rellena: solidez, circularidad y rectangularidad
    ext_cnts, _ = cv2.findContours(norm_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled_mask = np.zeros_like(norm_mask)
    if ext_cnts:
        cv2.drawContours(filled_mask, ext_cnts, -1, 255, thickness=-1)
    union_cnts, _ = cv2.findContours(filled_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    filled_solidity = 0.0
    filled_circularity = 0.0
    filled_rectangularity = 0.0
    fill_ink_ratio = 0.0

    if union_cnts:
        main_c = max(union_cnts, key=cv2.contourArea)
        f_area = float(cv2.contourArea(main_c))
        f_peri = float(cv2.arcLength(main_c, True))
        hull = cv2.convexHull(main_c)
        hull_area = max(float(cv2.contourArea(hull)), 1.0)
        _, _, bw, bh = cv2.boundingRect(main_c)
        bbox_area = max(float(bw * bh), 1.0)

        filled_solidity = f_area / hull_area
        filled_circularity = (4.0 * math.pi * f_area) / (f_peri * f_peri + 1e-6)
        filled_rectangularity = f_area / bbox_area
        fill_ink_ratio = float(np.count_nonzero(norm_mask)) / max(f_area, 1.0)

    # Comprobar cuadrado negro sólido con margen blanco interior (ej. foto del tablero físico)
    if (
        not has_hole
        and center_density > 0.85
        and filled_solidity > 0.90
        and filled_rectangularity > 0.86
        and filled_circularity < 0.835
        and fill_ink_ratio > 0.85
    ):
        # Verificar que no sea muy saturado (un bloque negro/gris es poco saturado)
        hsv_fg = cv2.cvtColor(inner_bgr, cv2.COLOR_BGR2HSV)
        mean_sat = float(np.mean(hsv_fg[mask > 0, 1])) if np.any(mask > 0) else 0.0
        if mean_sat < 70.0:
            return CellClassification(
                BLOCK,
                0.92,
                {
                    "inset_square": 1.0,
                    "filled_rectangularity": filled_rectangularity,
                    "filled_circularity": filled_circularity,
                },
            )

    # Correlación con plantillas canónicas de 'O' y 'X'
    best_o_sim = max(_cosine_sim(norm_f, t) for t in _O_TEMPLATES)
    best_x_sim = max(_cosine_sim(norm_f, t) for t in _X_TEMPLATES)

    # Combinación ponderada de evidencias
    score_o = 0.0
    score_x = 0.0

    # A. Densidad centro vs anillo
    if center_density < 0.18 and ring_density > 0.12:
        score_o += 2.2
    elif center_density > 0.38:
        # Un círculo relleno también tiene centro alto, distinguirlo por circularidad y solidez
        if filled_solidity > 0.88 and filled_circularity > 0.82 and axis_diag_ratio > 0.72:
            score_o += 1.6
        else:
            score_x += 2.1

    # B. Agujero interior
    if has_hole:
        score_o += 2.6

    # C. Silueta (solidez + circularidad)
    if filled_solidity > 0.80 and filled_circularity > 0.65:
        score_o += 2.0
    elif filled_solidity < 0.62:
        score_x += 2.1

    # D. Simetría angular (ejes vs diagonales)
    if axis_diag_ratio > 0.62:
        score_o += 1.6
    elif axis_diag_ratio < 0.40:
        score_x += 1.9

    # E. Plantillas
    sim_diff = best_o_sim - best_x_sim
    if sim_diff >= 0:
        score_o += 3.2 * sim_diff
    else:
        score_x += 3.2 * (-sim_diff)

    symbol = CIRCLE if score_o >= score_x else CROSS
    confidence = abs(score_o - score_x) / (score_o + score_x + 1e-6)

    features = {
        "center_density": round(center_density, 3),
        "ring_density": round(ring_density, 3),
        "has_hole": float(has_hole),
        "filled_solidity": round(filled_solidity, 3),
        "filled_circularity": round(filled_circularity, 3),
        "axis_diag_ratio": round(axis_diag_ratio, 3),
        "best_o_sim": round(best_o_sim, 3),
        "best_x_sim": round(best_x_sim, 3),
        "score_o": round(score_o, 3),
        "score_x": round(score_x, 3),
    }
    return CellClassification(symbol, float(confidence), features)


def _classify_warped_board(
    image_bgr: np.ndarray,
    board_quad: np.ndarray,
    detected_n: int,
    grid_score: float = 0.0,
    warped_bgr: Optional[np.ndarray] = None,
) -> VisionResult:
    """Rectifica el tablero, normaliza iluminación y clasifica todas las celdas N x N."""
    ordered_quad = _order_quad_points(board_quad)
    if warped_bgr is None:
        warp_size = max(600, detected_n * 100)
        warped_bgr = _warp_from_quad(image_bgr, ordered_quad, warp_size)

    warped_gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)
    h_prof, v_prof, _, _ = _compute_line_profiles_with_strength(warped_gray)
    sharpness = float(cv2.Laplacian(warped_gray, cv2.CV_64F).var())
    x_lines, y_lines = _refine_grid_lines(warped_gray, detected_n)
    norm_bgr, norm_gray = _normalize_illumination(warped_bgr, x_lines, y_lines)

    board: List[List[str]] = []
    confidences: List[List[float]] = []
    clear_cell_bg: List[float] = []

    for r in range(detected_n):
        row_syms: List[str] = []
        row_confs: List[float] = []
        y0, y1 = y_lines[r], y_lines[r + 1]
        my = max(2, int(0.15 * (y1 - y0)))
        for c in range(detected_n):
            x0, x1 = x_lines[c], x_lines[c + 1]
            mx = max(2, int(0.15 * (x1 - x0)))
            cell_bgr = norm_bgr[y0:y1, x0:x1]
            cell_gray = norm_gray[y0:y1, x0:x1]
            cls = classify_cell(cell_bgr, cell_gray)
            row_syms.append(cls.symbol)
            row_confs.append(cls.confidence)
            if cls.symbol != BLOCK:
                patch = warped_gray[y0 + my : y1 - my, x0 + mx : x1 - mx]
                if patch.size > 0:
                    clear_cell_bg.append(float(np.percentile(patch, 85)))
        board.append(row_syms)
        confidences.append(row_confs)

    if len(clear_cell_bg) >= 4:
        vals = np.asarray(clear_cell_bg, dtype=np.float32)
        illum_uniformity = min(1.0, float(np.percentile(vals, 15) / max(float(np.percentile(vals, 85)), 1.0)))
    else:
        illum_uniformity = 1.0

    return VisionResult(
        board=board,
        grid_size=detected_n,
        confidences=confidences,
        original_image=image_bgr,
        board_quad=ordered_quad,
        warped_bgr=warped_bgr,
        x_lines=x_lines,
        y_lines=y_lines,
        grid_score=float(grid_score),
        norm_bgr=norm_bgr,
        h_profile=h_prof,
        v_profile=v_prof,
        sharpness=sharpness,
        illum_uniformity=illum_uniformity,
    )


def detect_board_quad_fast(
    frame_bgr: np.ndarray,
    grid_size: Optional[int] = None,
    allowed_sizes: Tuple[int, ...] = CAMERA_GRID_CANDIDATES,
    allow_full_image: bool = False,
    min_grid_score: float = 0.66,
) -> Optional[Tuple[np.ndarray, int, float]]:
    """
    Detecta rápidamente el cuadrilátero del tablero y su tamaño N en un frame de cámara.
    Devuelve (quad_en_frame, N, grid_score) o None si no se detecta ningún tablero válido.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return None

    h, w = frame_bgr.shape[:2]
    max_dim = max(h, w)
    scale = 1.0
    work = frame_bgr
    if max_dim > 720:
        scale = 720.0 / float(max_dim)
        work = cv2.resize(
            frame_bgr,
            (int(round(w * scale)), int(round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )

    candidates = _extract_quad_candidates(
        work,
        allow_full_image=allow_full_image,
        min_area_frac=0.025,
    )
    if not candidates:
        return None

    cand_ns = (grid_size,) if grid_size is not None else tuple(allowed_sizes)
    eval_size = 400 if any(n >= 9 for n in cand_ns) else 360
    work_area = float(work.shape[0] * work.shape[1])

    best_quad: Optional[np.ndarray] = None
    best_n = cand_ns[0]
    best_total_score = -1e9
    best_avg_score = -1e9
    best_min_axis = -1e9

    for quad in candidates:
        warped_small = _warp_from_quad(work, quad, eval_size)
        warped_gray = cv2.cvtColor(warped_small, cv2.COLOR_BGR2GRAY)
        if float(np.std(warped_gray)) < 14.0:
            continue

        n_est, avg_score, min_axis, min_peak_ratio, min_raw_contrast = _estimate_grid_size_validated(
            warped_gray, cand_ns
        )
        if min_raw_contrast < 11.0 or min_peak_ratio < 0.72:
            continue

        area_frac = cv2.contourArea(quad) / work_area
        total_score = avg_score + 0.16 * math.sqrt(max(area_frac, 1e-4))
        if total_score > best_total_score:
            best_total_score = total_score
            best_quad = quad
            best_n = n_est
            best_avg_score = avg_score
            best_min_axis = min_axis

    if best_quad is None:
        return None
    if best_avg_score < min_grid_score or best_min_axis < (min_grid_score * 0.76):
        return None

    orig_quad = best_quad / float(scale)
    orig_quad[:, 0] = np.clip(orig_quad[:, 0], 0.0, float(w - 1))
    orig_quad[:, 1] = np.clip(orig_quad[:, 1], 0.0, float(h - 1))
    return _order_quad_points(orig_quad), int(best_n), float(best_avg_score)


def verify_board_quad_present(
    frame_bgr: np.ndarray,
    board_quad: np.ndarray,
    grid_size: int,
    min_grid_score: float = 0.40,
) -> bool:
    """
    Verifica rápidamente si un cuadrilátero seguido (p. ej. por flujo óptico) sigue
    conteniendo la estructura de cuadrícula N x N del tablero en el frame actual.
    """
    if frame_bgr is None or frame_bgr.size == 0 or board_quad is None or board_quad.shape != (4, 2):
        return False
    h, w = frame_bgr.shape[:2]
    if not _is_valid_quad(board_quad, min_area=0.02 * float(h * w)):
        return False

    warped_small = _warp_from_quad(frame_bgr, board_quad, 260)
    warped_gray = cv2.cvtColor(warped_small, cv2.COLOR_BGR2GRAY)
    if float(np.std(warped_gray)) < 12.0:
        return False

    _, avg_score, min_axis, min_peak_ratio, min_raw_contrast = _estimate_grid_size_validated(
        warped_gray, (int(grid_size),)
    )
    if min_raw_contrast < 9.0 or min_peak_ratio < 0.60:
        return False
    return avg_score >= min_grid_score and min_axis >= (min_grid_score * 0.70)


def extract_board_from_frame(
    frame_bgr: np.ndarray,
    grid_size: Optional[int] = None,
    allowed_sizes: Tuple[int, ...] = CAMERA_GRID_CANDIDATES,
    allow_full_image: bool = False,
    min_grid_score: float = 0.66,
    known_quad: Optional[np.ndarray] = None,
) -> Optional[VisionResult]:
    """
    Detecta y lee un tablero Marupeke directamente desde un frame BGR en memoria (webcam).
    Devuelve None si no hay un tablero válido en escena.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return None

    if known_quad is not None and grid_size is not None:
        board_quad = _order_quad_points(known_quad)
        detected_n = int(grid_size)
        g_score = 1.0
    else:
        det = detect_board_quad_fast(
            frame_bgr,
            grid_size=grid_size,
            allowed_sizes=allowed_sizes,
            allow_full_image=allow_full_image,
            min_grid_score=min_grid_score,
        )
        if det is None:
            return None
        board_quad, detected_n, g_score = det

    result = _classify_warped_board(frame_bgr, board_quad, detected_n, grid_score=g_score)

    # Validación semántica anti falsos positivos (cuadrículas vacías o superficies oscuras)
    n_cells = detected_n * detected_n
    n_clues = sum(
        1
        for row in result.board
        for sym in row
        if sym in (BLOCK, CIRCLE, CROSS)
    )
    n_blocks = sum(
        1
        for row in result.board
        for sym in row
        if sym == BLOCK
    )
    if n_clues < 2 or n_blocks > 0.62 * float(n_cells):
        return None

    return result


def draw_ar_quad_frame(
    img: np.ndarray,
    board_quad: np.ndarray,
    color: Tuple[int, int, int],
    label: Optional[str] = None,
    bg_color: Tuple[int, int, int] = (18, 24, 34),
    bracket_frac: float = 0.16,
) -> None:
    """Dibuja un marco limpio estilo visor AR con escuadras en las 4 esquinas y etiqueta opcional."""
    dst = _order_quad_points(board_quad)
    quad_i32 = dst.astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [quad_i32], True, color, 2, cv2.LINE_AA)

    for i in range(4):
        p = dst[i]
        p_next = dst[(i + 1) % 4]
        p_prev = dst[(i - 1) % 4]
        v1 = (p_next - p) * bracket_frac
        v2 = (p_prev - p) * bracket_frac
        pt = tuple(p.astype(int))
        cv2.line(img, pt, tuple((p + v1).astype(int)), color, 4, cv2.LINE_AA)
        cv2.line(img, pt, tuple((p + v2).astype(int)), color, 4, cv2.LINE_AA)
        cv2.circle(img, pt, 4, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, pt, 3, color, -1, cv2.LINE_AA)

    if label:
        fh, fw = img.shape[:2]
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
        tx = int(max(10, min(fw - tw - 24, dst[0][0])))
        ty = int(max(30, dst[0][1] - 12))
        cv2.rectangle(img, (tx - 6, ty - th - 8), (tx + tw + 10, ty + 6), bg_color, -1)
        cv2.rectangle(img, (tx - 6, ty - th - 8), (tx + tw + 10, ty + 6), color, 1, cv2.LINE_AA)
        cv2.putText(img, label, (tx + 2, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.56, color, 2, cv2.LINE_AA)


def render_ar_solution_overlay(
    frame_bgr: np.ndarray,
    board_quad: np.ndarray,
    initial_board: List[List[str]],
    solution_board: List[List[str]],
    x_lines: Optional[List[int]] = None,
    y_lines: Optional[List[int]] = None,
    warp_size: Optional[int] = None,
    show_grid: bool = True,
) -> np.ndarray:
    """
    Superpone en Realidad Aumentada la solución de las celdas vacías directamente
    sobre el tablero detectado respetando su perspectiva en la imagen de cámara.
    """
    n = len(initial_board)
    size = warp_size if warp_size is not None else max(600, n * 100)
    fh, fw = frame_bgr.shape[:2]

    if x_lines is not None and len(x_lines) == n + 1:
        xs = [int(v) for v in x_lines]
    else:
        xs = [int(round(k * (size - 1) / float(n))) for k in range(n + 1)]

    if y_lines is not None and len(y_lines) == n + 1:
        ys = [int(v) for v in y_lines]
    else:
        ys = [int(round(k * (size - 1) / float(n))) for k in range(n + 1)]

    overlay = np.zeros((size, size, 3), dtype=np.uint8)
    alpha = np.zeros((size, size), dtype=np.uint8)

    if show_grid:
        for x in xs:
            cv2.line(overlay, (x, 0), (x, size - 1), (90, 230, 140), 1, cv2.LINE_AA)
            cv2.line(alpha, (x, 0), (x, size - 1), 70, 1, cv2.LINE_AA)
        for y in ys:
            cv2.line(overlay, (0, y), (size - 1, y), (90, 230, 140), 1, cv2.LINE_AA)
            cv2.line(alpha, (0, y), (size - 1, y), 70, 1, cv2.LINE_AA)

    for r in range(n):
        y0, y1 = ys[r], ys[r + 1]
        cy = (y0 + y1) // 2
        cell_h = max(1, y1 - y0)
        for c in range(n):
            if initial_board[r][c] != EMPTY:
                continue
            x0, x1 = xs[c], xs[c + 1]
            cx = (x0 + x1) // 2
            cell_w = max(1, x1 - x0)

            sol_sym = solution_board[r][c]
            min_dim = min(cell_w, cell_h)
            rad = max(6, int(round(min_dim * 0.29)))
            thick = max(2, int(round(min_dim * 0.085)))
            halo_thick = thick + max(2, thick // 2 + 1)

            pad = max(2, min_dim // 14)
            if x1 - pad > x0 + pad and y1 - pad > y0 + pad:
                tint = (255, 225, 195) if sol_sym == CIRCLE else (210, 210, 255)
                cv2.rectangle(overlay, (x0 + pad, y0 + pad), (x1 - pad, y1 - pad), tint, -1)
                cv2.rectangle(alpha, (x0 + pad, y0 + pad), (x1 - pad, y1 - pad), 36, -1)

            if sol_sym == CIRCLE:
                color = (245, 145, 25)
                cv2.circle(overlay, (cx, cy), rad, (255, 255, 255), halo_thick, cv2.LINE_AA)
                cv2.circle(alpha, (cx, cy), rad, 235, halo_thick, cv2.LINE_AA)
                cv2.circle(overlay, (cx, cy), rad, color, thick, cv2.LINE_AA)
                cv2.circle(alpha, (cx, cy), rad, 240, thick, cv2.LINE_AA)
            elif sol_sym == CROSS:
                color = (45, 55, 245)
                p1, p2 = (cx - rad, cy - rad), (cx + rad, cy + rad)
                p3, p4 = (cx + rad, cy - rad), (cx - rad, cy + rad)
                for a_pt, b_pt in ((p1, p2), (p3, p4)):
                    cv2.line(overlay, a_pt, b_pt, (255, 255, 255), halo_thick, cv2.LINE_AA)
                    cv2.line(alpha, a_pt, b_pt, 235, halo_thick, cv2.LINE_AA)
                    cv2.line(overlay, a_pt, b_pt, color, thick, cv2.LINE_AA)
                    cv2.line(alpha, a_pt, b_pt, 240, thick, cv2.LINE_AA)

    src = np.array(
        [[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]],
        dtype=np.float32,
    )
    dst = _order_quad_points(board_quad)
    M = cv2.getPerspectiveTransform(src, dst)

    warped_overlay = cv2.warpPerspective(overlay, M, (fw, fh), flags=cv2.INTER_LINEAR)
    warped_alpha = cv2.warpPerspective(alpha, M, (fw, fh), flags=cv2.INTER_LINEAR)

    a_f = (warped_alpha.astype(np.float32) / 255.0)[:, :, None]
    out = (
        frame_bgr.astype(np.float32) * (1.0 - a_f)
        + warped_overlay.astype(np.float32) * a_f
    )
    out_u8 = np.clip(out, 0, 255).astype(np.uint8)

    # Marco AR esmeralda con escuadras y etiqueta limpia
    draw_ar_quad_frame(
        out_u8,
        dst,
        color=(80, 235, 145),
        label=f"AR {n}x{n} RESUELTO",
        bg_color=(16, 40, 28),
    )
    return out_u8


def extract_board_from_image(
    image_path: str | Path,
    grid_size: Optional[int] = None,
) -> VisionResult:
    """
    Lee una imagen de un Marupeke sin resolver y devuelve el tablero detectado y metadatos.
    """
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró la imagen: {path}")

    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"No se pudo decodificar la imagen: {path}")

    # Redimensionar si es excesivamente grande para acelerar manteniendo buena resolución
    h, w = img.shape[:2]
    max_dim = max(h, w)
    if max_dim > 1600:
        scale = 1600.0 / float(max_dim)
        img = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)

    warped_bgr, board_quad, detected_n = detect_and_warp_board(img, grid_size=grid_size)
    return _classify_warped_board(img, board_quad, detected_n, warped_bgr=warped_bgr)


def save_debug_visualization(
    vision_result: VisionResult,
    output_path: str | Path,
    solution_board: Optional[List[List[str]]] = None,
) -> Path:
    """
    Guarda una imagen de depuración comparativa:
      [Imagen original con contorno] | [Tablero detectado] | [Solución (si existe)]
    """
    panel_h = vision_result.warped_bgr.shape[0]

    # Panel 1: imagen original con el cuadrilátero detectado
    orig_vis = vision_result.original_image.copy()
    quad_i32 = vision_result.board_quad.astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(orig_vis, [quad_i32], True, (0, 220, 0), max(2, orig_vis.shape[0] // 180))
    oh, ow = orig_vis.shape[:2]
    scale = panel_h / float(oh)
    panel1 = cv2.resize(orig_vis, (int(round(ow * scale)), panel_h), interpolation=cv2.INTER_AREA)

    # Panel 2: tablero rectificado + líneas detectadas + etiquetas reconocidas
    panel2 = vision_result.warped_bgr.copy()
    n = vision_result.grid_size
    for x in vision_result.x_lines:
        cv2.line(panel2, (x, 0), (x, panel_h - 1), (0, 200, 0), 1)
    for y in vision_result.y_lines:
        cv2.line(panel2, (0, y), (panel2.shape[1] - 1, y), (0, 200, 0), 1)

    for r in range(n):
        cy = (vision_result.y_lines[r] + vision_result.y_lines[r + 1]) // 2
        y_top = vision_result.y_lines[r]
        for c in range(n):
            cx = (vision_result.x_lines[c] + vision_result.x_lines[c + 1]) // 2
            x_left = vision_result.x_lines[c]
            sym = vision_result.board[r][c]
            color = {
                BLOCK: (0, 255, 255),
                CIRCLE: (240, 120, 0),
                CROSS: (0, 0, 240),
                EMPTY: (120, 160, 120),
            }[sym]
            cv2.putText(
                panel2,
                sym,
                (x_left + 6, y_top + 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2,
                cv2.LINE_AA,
            )

    panels = [panel1, panel2]

    # Panel 3: solución superpuesta (resaltando celdas recién resueltas)
    if solution_board is not None:
        panel3 = vision_result.warped_bgr.copy()
        for r in range(n):
            y0, y1 = vision_result.y_lines[r], vision_result.y_lines[r + 1]
            cy = (y0 + y1) // 2
            cell_h = y1 - y0
            for c in range(n):
                x0, x1 = vision_result.x_lines[c], vision_result.x_lines[c + 1]
                cx = (x0 + x1) // 2
                cell_w = x1 - x0
                if vision_result.board[r][c] == EMPTY:
                    sol_sym = solution_board[r][c]
                    rad = int(min(cell_w, cell_h) * 0.28)
                    if sol_sym == CIRCLE:
                        cv2.circle(panel3, (cx, cy), rad, (235, 130, 20), 4, cv2.LINE_AA)
                    elif sol_sym == CROSS:
                        cv2.line(panel3, (cx - rad, cy - rad), (cx + rad, cy + rad), (35, 45, 235), 4, cv2.LINE_AA)
                        cv2.line(panel3, (cx + rad, cy - rad), (cx - rad, cy + rad), (35, 45, 235), 4, cv2.LINE_AA)
        panels.append(panel3)

    # Añadir barra de título superior a cada panel
    titles = ["1. Foto + Deteccion", "2. Tablero Reconocido", "3. Solucion Marupeke"]
    labeled = []
    for idx, p_img in enumerate(panels):
        header = np.full((34, p_img.shape[1], 3), 35, dtype=np.uint8)
        cv2.putText(
            header,
            titles[idx],
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        labeled.append(np.vstack([header, p_img]))

    sep = np.full((labeled[0].shape[0], 6, 3), 80, dtype=np.uint8)
    combined = labeled[0]
    for p_img in labeled[1:]:
        combined = np.hstack([combined, sep, p_img])

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), combined)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Detector de tablero Marupeke desde imagen.")
    parser.add_argument("image", help="Ruta a la foto o captura del Marupeke sin resolver.")
    parser.add_argument(
        "--grid-size",
        type=int,
        default=None,
        help="Tamaño N del tablero NxN (por defecto: autodetección).",
    )
    parser.add_argument("--debug-out", default="debug_vision.png", help="Ruta de imagen de depuración.")
    args = parser.parse_args()

    res = extract_board_from_image(args.image, grid_size=args.grid_size)
    print(format_board(res.board, f"Tablero detectado ({res.grid_size}x{res.grid_size}):"))
    out_file = save_debug_visualization(res, args.debug_out)
    print(f"Imagen de depuración guardada en: {out_file}")
