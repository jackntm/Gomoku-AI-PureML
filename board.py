"""
board.py - Gomoku (Cờ Caro) Board Logic
Board size: 15x15
Win condition: 5 in a row (horizontally, vertically, diagonally)
"""

BOARD_SIZE = 15
EMPTY = 0
BLACK = 1  # Player 1 / AI
WHITE = 2  # Player 2 / Human or AI


class Board:
    """Represents the Gomoku board state."""

    DIRECTIONS = [(1, 0), (0, 1), (1, 1), (1, -1)]  # H, V, D1, D2

    def __init__(self, size: int = BOARD_SIZE):
        self.size = size
        self.grid = [[EMPTY] * size for _ in range(size)]
        self.move_history: list[tuple[int, int, int]] = []  # (row, col, player)
        self.last_move: tuple[int, int] | None = None
        self.winner: int = EMPTY
        self._move_count = 0

    # ------------------------------------------------------------------
    # Core operations
    # ------------------------------------------------------------------

    def copy(self) -> "Board":
        b = Board(self.size)
        b.grid = [row[:] for row in self.grid]
        b.move_history = self.move_history[:]
        b.last_move = self.last_move
        b.winner = self.winner
        b._move_count = self._move_count
        return b

    def is_valid_move(self, row: int, col: int) -> bool:
        return (0 <= row < self.size and
                0 <= col < self.size and
                self.grid[row][col] == EMPTY and
                self.winner == EMPTY)

    def make_move(self, row: int, col: int, player: int) -> bool:
        if not self.is_valid_move(row, col):
            return False
        self.grid[row][col] = player
        self.move_history.append((row, col, player))
        self.last_move = (row, col)
        self._move_count += 1
        if self._check_win(row, col, player):
            self.winner = player
        return True

    def undo_move(self) -> tuple[int, int, int] | None:
        if not self.move_history:
            return None
        row, col, player = self.move_history.pop()
        self.grid[row][col] = EMPTY
        self.winner = EMPTY
        self._move_count -= 1
        self.last_move = (self.move_history[-1][0], self.move_history[-1][1]) if self.move_history else None
        return row, col, player

    # ------------------------------------------------------------------
    # Win detection
    # ------------------------------------------------------------------

    def _check_win(self, row: int, col: int, player: int) -> bool:
        for dr, dc in self.DIRECTIONS:
            count = 1
            for sign in (1, -1):
                r, c = row + sign * dr, col + sign * dc
                while 0 <= r < self.size and 0 <= c < self.size and self.grid[r][c] == player:
                    count += 1
                    r += sign * dr
                    c += sign * dc
            if count >= 5:
                return True
        return False

    def check_win_at(self, row: int, col: int) -> int:
        """Return player who wins at (row,col), else EMPTY."""
        player = self.grid[row][col]
        if player == EMPTY:
            return EMPTY
        return player if self._check_win(row, col, player) else EMPTY

    def is_terminal(self) -> bool:
        return self.winner != EMPTY or self._move_count == self.size * self.size

    def is_draw(self) -> bool:
        return self.winner == EMPTY and self._move_count == self.size * self.size

    # ------------------------------------------------------------------
    # Move generation (candidate moves near existing stones)
    # ------------------------------------------------------------------

    def get_candidate_moves(self, radius: int = 2) -> list[tuple[int, int]]:
        """Return empty cells within `radius` of any placed stone, sorted by center distance."""
        if self._move_count == 0:
            center = self.size // 2
            return [(center, center)]

        candidates = set()
        for r in range(self.size):
            for c in range(self.size):
                if self.grid[r][c] != EMPTY:
                    for dr in range(-radius, radius + 1):
                        for dc in range(-radius, radius + 1):
                            nr, nc = r + dr, c + dc
                            if 0 <= nr < self.size and 0 <= nc < self.size and self.grid[nr][nc] == EMPTY:
                                candidates.add((nr, nc))

        center = self.size / 2
        return sorted(candidates, key=lambda p: abs(p[0] - center) + abs(p[1] - center))

    def get_all_empty(self) -> list[tuple[int, int]]:
        return [(r, c) for r in range(self.size) for c in range(self.size) if self.grid[r][c] == EMPTY]

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def get_cell(self, row: int, col: int) -> int:
        return self.grid[row][col]

    def opponent(self, player: int) -> int:
        return WHITE if player == BLACK else BLACK

    def move_count(self) -> int:
        return self._move_count

    def __repr__(self) -> str:
        symbols = {EMPTY: ".", BLACK: "X", WHITE: "O"}
        rows = []
        for r in range(self.size):
            rows.append(" ".join(symbols[self.grid[r][c]] for c in range(self.size)))
        return "\n".join(rows)