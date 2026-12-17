"""
Algoritmo resolutor de puzzles Marupeke (propagación de restricciones + backtracking).

Reglas de Marupeke:
  - Tablero cuadrado N x N con celdas bloqueadas ('#'), pistas iniciales ('O', 'X')
    y celdas vacías ('.').
  - Todas las celdas vacías deben rellenarse con 'O' o 'X'.
  - No puede haber 3 símbolos iguales consecutivos ('O-O-O' o 'X-X-X')
    en horizontal, vertical ni en ninguna de las dos diagonales.
  - Los cuadrados negros ('#') bloquean las secuencias y no cuentan como 'O' ni 'X'.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

EMPTY = "."
BLOCK = "#"
CIRCLE = "O"
CROSS = "X"
VALID_CELLS = {EMPTY, BLOCK, CIRCLE, CROSS}

DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))


@dataclass
class SolveResult:
    solved: bool
    initial_board: List[List[str]]
    solution: Optional[List[List[str]]] = None
    move_order: List[Tuple[int, int, str]] = field(default_factory=list)
    num_solutions: int = 0
    error: Optional[str] = None


@dataclass
class MoveExplanation:
    row: int
    col: int
    symbol: str
    reason: str
    triplet: Optional[Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]] = None
    direction_name: str = ""


def opposite(sym: str) -> str:
    return CROSS if sym == CIRCLE else CIRCLE


def _build_triplets(n: int):
    """Precalcula todos los tripletes consecutivos de longitud 3 y el índice por celda."""
    triplets: List[Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]] = []
    cell_to_triplets: List[List[List[int]]] = [[[] for _ in range(n)] for _ in range(n)]

    for r in range(n):
        for c in range(n):
            for dr, dc in DIRECTIONS:
                r2, c2 = r + 2 * dr, c + 2 * dc
                if 0 <= r2 < n and 0 <= c2 < n:
                    t_idx = len(triplets)
                    p0 = (r, c)
                    p1 = (r + dr, c + dc)
                    p2 = (r2, c2)
                    triplets.append((p0, p1, p2))
                    cell_to_triplets[p0[0]][p0[1]].append(t_idx)
                    cell_to_triplets[p1[0]][p1[1]].append(t_idx)
                    cell_to_triplets[p2[0]][p2[1]].append(t_idx)

    return triplets, cell_to_triplets


def validate_board(board: List[List[str]]) -> List[Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int], str]]:
    """
    Valida que no existan 3 símbolos iguales ('O' o 'X') consecutivos en el tablero.
    Devuelve la lista de infracciones encontradas.
    """
    n = len(board)
    if n == 0 or any(len(row) != n for row in board):
        raise ValueError("El tablero debe ser una matriz cuadrada N x N no vacía.")

    for r in range(n):
        for c in range(n):
            if board[r][c] not in VALID_CELLS:
                raise ValueError(f"Símbolo inválido '{board[r][c]}' en ({r}, {c}).")

    triplets, _ = _build_triplets(n)
    violations = []
    for p0, p1, p2 in triplets:
        v0 = board[p0[0]][p0[1]]
        if v0 in (CIRCLE, CROSS):
            if board[p1[0]][p1[1]] == v0 and board[p2[0]][p2[1]] == v0:
                violations.append((p0, p1, p2, v0))
    return violations


def _propagate(
    grid: List[List[str]],
    triplets: List[Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]],
    cell_to_triplets: List[List[List[int]]],
    initial_triplets: Optional[List[int]] = None,
) -> Tuple[bool, List[Tuple[int, int, str]]]:
    """
    Propagación de restricciones (deducción lógica):
      - Si un triplete tiene dos 'O' y un '.', el '.' DEBE ser 'X' (y viceversa).
      - Si un triplete tiene tres 'O' o tres 'X', hay contradicción -> False.
    Devuelve (ok, lista_de_asignaciones_realizadas).
    """
    assigned: List[Tuple[int, int, str]] = []
    in_queue = set()
    queue: deque[int] = deque()

    if initial_triplets is None:
        for idx in range(len(triplets)):
            queue.append(idx)
            in_queue.add(idx)
    else:
        for idx in initial_triplets:
            if idx not in in_queue:
                queue.append(idx)
                in_queue.add(idx)

    while queue:
        t_idx = queue.popleft()
        in_queue.discard(t_idx)

        p0, p1, p2 = triplets[t_idx]
        vals = (grid[p0[0]][p0[1]], grid[p1[0]][p1[1]], grid[p2[0]][p2[1]])

        # Si contiene un bloque negro, nunca puede formar 3 en raya
        if BLOCK in vals:
            continue

        o_count = vals.count(CIRCLE)
        x_count = vals.count(CROSS)
        e_count = vals.count(EMPTY)

        if o_count == 3 or x_count == 3:
            return False, assigned

        forced_sym: Optional[str] = None
        if o_count == 2 and e_count == 1:
            forced_sym = CROSS
        elif x_count == 2 and e_count == 1:
            forced_sym = CIRCLE

        if forced_sym is not None:
            for (r, c), v in zip((p0, p1, p2), vals):
                if v == EMPTY:
                    grid[r][c] = forced_sym
                    assigned.append((r, c, forced_sym))
                    for nt in cell_to_triplets[r][c]:
                        if nt not in in_queue:
                            queue.append(nt)
                            in_queue.add(nt)
                    break

    return True, assigned


def _select_branch_cell(
    grid: List[List[str]],
    triplets: List[Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]],
    cell_to_triplets: List[List[List[int]]],
) -> Optional[Tuple[int, int]]:
    """
    Heurística de selección de celda vacía: elige la celda vacía que participa en más
    tripletes activos (sin bloque negro) y con más vecinos ya asignados.
    """
    n = len(grid)
    best_cell: Optional[Tuple[int, int]] = None
    best_score = -1

    for r in range(n):
        for c in range(n):
            if grid[r][c] != EMPTY:
                continue
            score = 0
            for t_idx in cell_to_triplets[r][c]:
                p0, p1, p2 = triplets[t_idx]
                vals = (grid[p0[0]][p0[1]], grid[p1[0]][p1[1]], grid[p2[0]][p2[1]])
                if BLOCK in vals:
                    continue
                filled = (vals[0] in (CIRCLE, CROSS)) + (vals[1] in (CIRCLE, CROSS)) + (vals[2] in (CIRCLE, CROSS))
                score += 1 + 3 * filled
            if score > best_score:
                best_score = score
                best_cell = (r, c)

    return best_cell


def solve_marupeke(
    board: List[List[str]],
    check_unique: bool = True,
    timeout_sec: Optional[float] = None,
) -> SolveResult:
    """
    Resuelve un tablero Marupeke N x N mediante propagación de restricciones + backtracking.
    Si check_unique=True, comprueba si la solución es única (busca hasta 2 soluciones).
    Si timeout_sec se indica, aborta la búsqueda si se supera el límite de tiempo.
    """
    initial = [row[:] for row in board]
    try:
        violations = validate_board(initial)
    except ValueError as exc:
        return SolveResult(solved=False, initial_board=initial, error=str(exc))

    if violations:
        p0, p1, p2, sym = violations[0]
        return SolveResult(
            solved=False,
            initial_board=initial,
            error=(
                f"El tablero inicial ya incumple la regla de Marupeke: "
                f"3 '{sym}' seguidos en {p0}, {p1}, {p2}."
            ),
        )

    n = len(initial)
    triplets, cell_to_triplets = _build_triplets(n)
    max_solutions = 2 if check_unique else 1
    deadline = (time.monotonic() + timeout_sec) if timeout_sec is not None else None
    timed_out = False
    nodes = 0

    solutions: List[Tuple[List[List[str]], List[Tuple[int, int, str]]]] = []

    def backtrack(grid: List[List[str]], moves_so_far: List[Tuple[int, int, str]], dirty_triplets: Optional[List[int]]):
        nonlocal timed_out, nodes
        if timed_out or len(solutions) >= max_solutions:
            return
        nodes += 1
        if deadline is not None and (nodes & 127) == 0 and time.monotonic() >= deadline:
            timed_out = True
            return

        ok, deduced = _propagate(grid, triplets, cell_to_triplets, dirty_triplets)
        if not ok:
            # Deshacer asignaciones de esta rama
            for r, c, _ in deduced:
                grid[r][c] = EMPTY
            return

        moves_so_far.extend(deduced)

        cell = _select_branch_cell(grid, triplets, cell_to_triplets)
        if cell is None:
            # Todas las celdas están llenas y son válidas
            solutions.append(([row[:] for row in grid], list(moves_so_far)))
        else:
            r, c = cell
            for sym in (CIRCLE, CROSS):
                if timed_out or len(solutions) >= max_solutions:
                    break
                grid[r][c] = sym
                moves_so_far.append((r, c, sym))
                backtrack(grid, moves_so_far, cell_to_triplets[r][c])
                moves_so_far.pop()
                grid[r][c] = EMPTY

        # Deshacer deducciones de este nivel
        for _ in range(len(deduced)):
            r, c, _ = moves_so_far.pop()
            grid[r][c] = EMPTY

    work_grid = [row[:] for row in initial]
    backtrack(work_grid, [], None)

    if not solutions:
        err_msg = (
            "Tiempo de resolución excedido (posible error de lectura del tablero)."
            if timed_out
            else "No se encontró ninguna solución válida para este tablero Marupeke."
        )
        return SolveResult(
            solved=False,
            initial_board=initial,
            num_solutions=0,
            error=err_msg,
        )

    first_solution, move_order = solutions[0]
    return SolveResult(
        solved=True,
        initial_board=initial,
        solution=first_solution,
        move_order=move_order,
        num_solutions=len(solutions),
    )


def verify_solution(initial_board: List[List[str]], solved_board: List[List[str]]) -> bool:
    """Comprueba que solved_board es una solución válida y coherente con initial_board."""
    n = len(initial_board)
    if len(solved_board) != n or any(len(row) != n for row in solved_board):
        return False
    for r in range(n):
        for c in range(n):
            if solved_board[r][c] == EMPTY:
                return False
            if initial_board[r][c] != EMPTY and solved_board[r][c] != initial_board[r][c]:
                return False
    return len(validate_board(solved_board)) == 0


_DIRECTION_LABELS = {
    (0, 1): "fila",
    (1, 0): "columna",
    (1, 1): "diagonal",
    (1, -1): "diagonal",
}


def explain_move(board: List[List[str]], row: int, col: int, symbol: str) -> MoveExplanation:
    """
    Explica la deducción lógica detrás de colocar `symbol` en `(row, col)` sobre `board`.
    Si existe un triplete con dos símbolos opuestos y la celda actual vacía, lo devuelve.
    """
    n = len(board)
    opp = opposite(symbol)

    for dr, dc in DIRECTIONS:
        dir_name = _DIRECTION_LABELS[(dr, dc)]
        for offset in (0, -1, -2):
            r0, c0 = row + offset * dr, col + offset * dc
            r2, c2 = r0 + 2 * dr, c0 + 2 * dc
            if not (0 <= r0 < n and 0 <= c0 < n and 0 <= r2 < n and 0 <= c2 < n):
                continue
            p0 = (r0, c0)
            p1 = (r0 + dr, c0 + dc)
            p2 = (r2, c2)
            coords = (p0, p1, p2)
            vals = [board[pr][pc] for pr, pc in coords]
            if BLOCK in vals:
                continue
            other_vals = [board[pr][pc] for pr, pc in coords if (pr, pc) != (row, col)]
            if other_vals.count(opp) == 2:
                return MoveExplanation(
                    row=row,
                    col=col,
                    symbol=symbol,
                    reason=f"Evita 3 '{opp}' en {dir_name} -> '{symbol}' en ({row + 1}, {col + 1})",
                    triplet=coords,
                    direction_name=dir_name,
                )

    return MoveExplanation(
        row=row,
        col=col,
        symbol=symbol,
        reason=f"Deducción lógica única -> '{symbol}' en ({row + 1}, {col + 1})",
        triplet=None,
        direction_name="",
    )


def build_move_explanations(
    initial_board: List[List[str]],
    move_order: List[Tuple[int, int, str]],
) -> List[MoveExplanation]:
    """Simula el tablero paso a paso y genera una explicación para cada movimiento."""
    work = [row[:] for row in initial_board]
    explanations: List[MoveExplanation] = []
    for r, c, sym in move_order:
        explanations.append(explain_move(work, r, c, sym))
        work[r][c] = sym
    return explanations


def format_board(board: List[List[str]], title: Optional[str] = None) -> str:
    """Devuelve una representación ASCII legible del tablero."""
    n = len(board)
    lines = []
    if title:
        lines.append(title)
    header = "    " + " ".join(f"{c}" for c in range(n))
    border = "   +" + "--" * n + "-+"
    lines.append(header)
    lines.append(border)
    for r, row in enumerate(board):
        display_cells = []
        for cell in row:
            if cell == BLOCK:
                display_cells.append("■")
            elif cell == EMPTY:
                display_cells.append("·")
            else:
                display_cells.append(cell)
        lines.append(f" {r} | " + " ".join(display_cells) + " |")
    lines.append(border)
    return "\n".join(lines)


if __name__ == "__main__":
    # Pequeña prueba rápida con un tablero 6x6
    sample = [
        ["#", ".", ".", ".", ".", "."],
        [".", "O", ".", ".", ".", "#"],
        [".", ".", "#", "X", ".", "."],
        [".", ".", "O", "#", ".", "."],
        [".", "#", ".", ".", "X", "."],
        [".", ".", ".", ".", "#", "."],
    ]
    print(format_board(sample, "Tablero inicial de prueba:"))
    res = solve_marupeke(sample)
    if res.solved and res.solution is not None:
        print(format_board(res.solution, f"\nSolución (única={res.num_solutions == 1}):"))
        print(f"Válida: {verify_solution(sample, res.solution)} | Movimientos: {len(res.move_order)}")
    else:
        print("Error:", res.error)
