"""
Generador de puzzles Marupeke válidos con solución única e imágenes de ejemplo
(tanto digitales limpias como simulaciones realistas de foto con perspectiva y sombras).
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

from marupeke_solver import BLOCK, CIRCLE, CROSS, EMPTY, format_board, solve_marupeke


def generate_unique_puzzle(n: int = 6, num_blocks: int = 6, seed: int = 42) -> Tuple[List[List[str]], List[List[str]]]:
    """
    Genera un puzzle Marupeke N x N con solución única garantizada.
    Devuelve (tablero_inicial, tablero_resuelto).
    """
    rng = random.Random(seed)

    # 1. Crear una solución completa válida con bloques aleatorios
    for _ in range(100):
        board = [[EMPTY for _ in range(n)] for _ in range(n)]
        cells = [(r, c) for r in range(n) for c in range(n)]
        rng.shuffle(cells)
        for r, c in cells[:num_blocks]:
            board[r][c] = BLOCK

        # Semillar algunas celdas aleatorias para diversificar soluciones
        remaining = cells[num_blocks:]
        rng.shuffle(remaining)
        for r, c in remaining[: max(3, n // 2)]:
            board[r][c] = rng.choice([CIRCLE, CROSS])

        res = solve_marupeke(board, check_unique=False)
        if res.solved and res.solution is not None:
            full_solution = res.solution
            break
    else:
        raise RuntimeError("No se pudo generar un tablero base válido.")

    # 2. Ir eliminando pistas O/X mientras la solución siga siendo única
    puzzle = [row[:] for row in full_solution]
    ox_cells = [(r, c) for r in range(n) for c in range(n) if puzzle[r][c] in (CIRCLE, CROSS)]
    rng.shuffle(ox_cells)

    for r, c in ox_cells:
        saved = puzzle[r][c]
        puzzle[r][c] = EMPTY
        check = solve_marupeke(puzzle, check_unique=True)
        if not check.solved or check.num_solutions != 1:
            puzzle[r][c] = saved

    return puzzle, full_solution


def render_clean_board(
    board: List[List[str]],
    cell_px: int = 100,
    margin_px: int = 40,
    colored: bool = False,
    gray_blocks: bool = False,
    hand_drawn: bool = False,
    seed: int = 0,
) -> np.ndarray:
    """Renderiza un tablero Marupeke como imagen BGR limpia."""
    rng = random.Random(seed)
    n = len(board)
    grid_px = n * cell_px
    img_size = grid_px + 2 * margin_px
    img = np.full((img_size, img_size, 3), 252, dtype=np.uint8)

    block_color = (95, 95, 95) if gray_blocks else (22, 22, 22)
    o_color = (210, 110, 20) if colored else (25, 25, 25)
    x_color = (40, 45, 215) if colored else (25, 25, 25)

    # Dibujar contenido de celdas
    for r in range(n):
        y0 = margin_px + r * cell_px
        y1 = y0 + cell_px
        cy = (y0 + y1) // 2
        for c in range(n):
            x0 = margin_px + c * cell_px
            x1 = x0 + cell_px
            cx = (x0 + x1) // 2
            sym = board[r][c]

            if sym == BLOCK:
                cv2.rectangle(img, (x0 + 2, y0 + 2), (x1 - 2, y1 - 2), block_color, thickness=-1)
            elif sym == CIRCLE:
                rad = int(cell_px * 0.30)
                thick = max(3, cell_px // 15)
                if hand_drawn:
                    # Elipse ligeramente irregular con posible apertura mínima
                    ax = int(rad * rng.uniform(0.90, 1.08))
                    ay = int(rad * rng.uniform(0.90, 1.08))
                    ang = rng.uniform(-20, 20)
                    start_a = rng.uniform(0, 360)
                    end_a = start_a + rng.uniform(338, 360)
                    cv2.ellipse(
                        img,
                        (cx + rng.randint(-3, 3), cy + rng.randint(-3, 3)),
                        (ax, ay),
                        ang,
                        start_a,
                        end_a,
                        o_color,
                        thick,
                        cv2.LINE_AA,
                    )
                else:
                    cv2.circle(img, (cx, cy), rad, o_color, thickness=thick, lineType=cv2.LINE_AA)
            elif sym == CROSS:
                rad = int(cell_px * 0.28)
                thick = max(3, cell_px // 15)
                if hand_drawn:
                    jx = lambda: rng.randint(-4, 4)
                    cv2.line(img, (cx - rad + jx(), cy - rad + jx()), (cx + rad + jx(), cy + rad + jx()), x_color, thick, cv2.LINE_AA)
                    cv2.line(img, (cx + rad + jx(), cy - rad + jx()), (cx - rad + jx(), cy + rad + jx()), x_color, thick, cv2.LINE_AA)
                else:
                    cv2.line(img, (cx - rad, cy - rad), (cx + rad, cy + rad), x_color, thickness=thick, lineType=cv2.LINE_AA)
                    cv2.line(img, (cx + rad, cy - rad), (cx - rad, cy + rad), x_color, thickness=thick, lineType=cv2.LINE_AA)

    # Dibujar líneas de cuadrícula
    line_color = (30, 30, 30)
    for k in range(n + 1):
        pos = margin_px + k * cell_px
        thick = 4 if (k == 0 or k == n) else 2
        cv2.line(img, (margin_px, pos), (margin_px + grid_px, pos), line_color, thick)
        cv2.line(img, (pos, margin_px), (pos, margin_px + grid_px), line_color, thick)

    return img


def simulate_photo_effects(clean_board_img: np.ndarray, seed: int = 7) -> np.ndarray:
    """Simula una fotografía real con mesa de fondo, perspectiva inclinada, sombra y ruido."""
    rng = np.random.default_rng(seed)
    h, w = clean_board_img.shape[:2]
    out_w, out_h = int(w * 1.45), int(h * 1.35)

    # Fondo tipo escritorio ligeramente texturizado
    bg = np.full((out_h, out_w, 3), (145, 162, 178), dtype=np.float32)
    bg += rng.normal(0, 6.0, bg.shape).astype(np.float32)
    bg = np.clip(bg, 0, 255).astype(np.uint8)

    # Transformación de perspectiva simulando cámara inclinada
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    dst = np.array(
        [
            [out_w * 0.16, out_h * 0.12],
            [out_w * 0.86, out_h * 0.17],
            [out_w * 0.81, out_h * 0.89],
            [out_w * 0.11, out_h * 0.83],
        ],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(clean_board_img, M, (out_w, out_h), flags=cv2.INTER_CUBIC)
    mask = cv2.warpPerspective(np.full((h, w), 255, dtype=np.uint8), M, (out_w, out_h))

    composed = bg.copy()
    composed[mask > 128] = warped[mask > 128]

    # Gradiente de iluminación + sombra diagonal realista
    yy, xx = np.mgrid[0:out_h, 0:out_w].astype(np.float32)
    illum = 1.05 - 0.38 * (xx / out_w) - 0.18 * (yy / out_h)
    illum = np.clip(illum, 0.52, 1.08)[:, :, None]
    composed = np.clip(composed.astype(np.float32) * illum, 0, 255)

    # Ligero desenfoque óptico + ruido de sensor
    composed = cv2.GaussianBlur(composed.astype(np.uint8), (3, 3), 0.7).astype(np.float32)
    composed += rng.normal(0, 4.5, composed.shape).astype(np.float32)
    return np.clip(composed, 0, 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description="Genera imágenes de ejemplo de Marupeke sin resolver.")
    parser.add_argument("--out-dir", default="samples", help="Directorio de salida.")
    parser.add_argument("--grid-size", type=int, default=6, help="Tamaño N del tablero NxN.")
    parser.add_argument("--seed", type=int, default=1, help="Semilla aleatoria.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    puzzle, solution = generate_unique_puzzle(n=args.grid_size, num_blocks=args.grid_size, seed=args.seed)
    print(format_board(puzzle, f"Marupeke {args.grid_size}x{args.grid_size} generado (solución única):"))
    print(format_board(solution, "\nSolución de referencia:"))

    # 1. Captura digital limpia
    img_clean = render_clean_board(puzzle, cell_px=100, margin_px=35)
    p_clean = out_dir / f"marupeke_{args.grid_size}x{args.grid_size}_clean.png"
    cv2.imwrite(str(p_clean), img_clean)

    # 2. Foto realista (inclinada, sombra, trazo manuscrito, escritorio)
    img_hand = render_clean_board(puzzle, cell_px=100, margin_px=25, hand_drawn=True, seed=args.seed)
    img_photo = simulate_photo_effects(img_hand, seed=args.seed)
    p_photo = out_dir / f"marupeke_{args.grid_size}x{args.grid_size}_photo.jpg"
    cv2.imwrite(str(p_photo), img_photo, [cv2.IMWRITE_JPEG_QUALITY, 90])

    # 3. Captura recortada a ras y a color (sin margen externo, bloques grises)
    img_tight = render_clean_board(puzzle, cell_px=96, margin_px=0, colored=True, gray_blocks=True)
    p_tight = out_dir / f"marupeke_{args.grid_size}x{args.grid_size}_colored_tight.png"
    cv2.imwrite(str(p_tight), img_tight)

    print(f"\nImágenes guardadas en {out_dir}/:")
    print(f"  - {p_clean}")
    print(f"  - {p_photo}")
    print(f"  - {p_tight}")


if __name__ == "__main__":
    main()
