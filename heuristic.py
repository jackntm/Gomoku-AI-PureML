"""
heuristic.py - Heuristic Evaluation for Gomoku

Pattern scoring system:
  - Counts consecutive stones in 4 directions
  - Detects open/half-open/closed patterns
  - Assigns weights based on pattern danger level
"""

from board import Board, EMPTY, BLACK, WHITE

# ---------------------------------------------------------------------------
# Pattern scores (higher = more dangerous for opponent)
# ---------------------------------------------------------------------------

SCORE = {
    "FIVE":       10_000_000,   # 5 in a row -> WIN
    "OPEN_FOUR":    500_000,    # _XXXX_ -> immediate threat
    "HALF_FOUR":     50_000,    # XXXX_ or _XXXX -> 1 move to win
    "OPEN_THREE":    10_000,    # _XXX_ -> strong threat
    "HALF_THREE":     1_000,    # _XXX or XXX_ with one end blocked
    "OPEN_TWO":         200,    # _XX_ -> potential
    "HALF_TWO":          50,    # _XX or XX_
    "ONE":               10,
}

ATTACK_WEIGHT = 1.0
DEFEND_WEIGHT = 0.9   # slightly less weight on defense


def evaluate_board(board: Board, player: int) -> float:
    """
    Evaluate the full board from `player`'s perspective.
    Positive = good for player, Negative = bad.
    """
    opponent = board.opponent(player)

    if board.winner == player:
        return SCORE["FIVE"] * 10
    if board.winner == opponent:
        return -SCORE["FIVE"] * 10

    attack = _score_player(board, player)
    defend = _score_player(board, opponent)
    return attack * ATTACK_WEIGHT - defend * DEFEND_WEIGHT


def _score_player(board: Board, player: int) -> float:
    """Sum all pattern scores for `player` across all lines."""
    total = 0.0
    size = board.size

    # Horizontal
    for r in range(size):
        total += _score_line([board.grid[r][c] for c in range(size)], player)

    # Vertical
    for c in range(size):
        total += _score_line([board.grid[r][c] for r in range(size)], player)

    # Diagonal \
    for start in range(-(size - 1), size):
        line = []
        for i in range(size):
            r, c = i, i - start
            if 0 <= r < size and 0 <= c < size:
                line.append(board.grid[r][c])
        if len(line) >= 5:
            total += _score_line(line, player)

    # Diagonal /
    for start in range(0, 2 * size - 1):
        line = []
        for i in range(size):
            r, c = i, start - i
            if 0 <= r < size and 0 <= c < size:
                line.append(board.grid[r][c])
        if len(line) >= 5:
            total += _score_line(line, player)

    return total


def _score_line(line: list[int], player: int) -> float:
    """Score a single line (row/col/diagonal) for `player`."""
    opponent = WHITE if player == BLACK else BLACK
    score = 0.0
    n = len(line)
    i = 0

    while i < n:
        if line[i] != player:
            i += 1
            continue

        # Count consecutive stones
        j = i
        while j < n and line[j] == player:
            j += 1
        count = j - i

        # Check open ends
        left_open = (i > 0 and line[i - 1] == EMPTY)
        right_open = (j < n and line[j] == EMPTY)

        if count >= 5:
            score += SCORE["FIVE"]
        elif count == 4:
            if left_open and right_open:
                score += SCORE["OPEN_FOUR"]
            elif left_open or right_open:
                score += SCORE["HALF_FOUR"]
        elif count == 3:
            if left_open and right_open:
                score += SCORE["OPEN_THREE"]
            elif left_open or right_open:
                score += SCORE["HALF_THREE"]
        elif count == 2:
            if left_open and right_open:
                score += SCORE["OPEN_TWO"]
            elif left_open or right_open:
                score += SCORE["HALF_TWO"]
        elif count == 1:
            if left_open or right_open:
                score += SCORE["ONE"]

        i = j

    return score


def evaluate_move(board: Board, row: int, col: int, player: int) -> float:
    """Quick evaluation of placing a stone at (row, col) for `player`."""
    board.grid[row][col] = player
    attack = _score_player(board, player)
    board.grid[row][col] = EMPTY
    return attack


def get_sorted_moves(board: Board, player: int, radius: int = 2) -> list[tuple[float, tuple[int, int]]]:
    """
    Return candidate moves sorted by heuristic value (descending).
    Used to improve alpha-beta move ordering.
    """
    opponent = board.opponent(player)
    moves = board.get_candidate_moves(radius)
    scored = []
    for (r, c) in moves:
        board.grid[r][c] = player
        atk = _score_player(board, player)
        board.grid[r][c] = opponent
        def_ = _score_player(board, opponent)
        board.grid[r][c] = EMPTY
        scored.append((atk + def_, (r, c)))
    scored.sort(reverse=True)
    return scored