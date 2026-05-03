"""
ui.py - Pygame UI for Gomoku
"""
import pygame
import sys
import math
import threading
import time
from board import Board, BLACK, WHITE, EMPTY

# ĐÃ IMPORT THÊM MLAgent và RandomAgent Ở ĐÂY
from agents import HumanAgent, MLAgent, RandomAgent

# ---------------------------------------------------------------------------
# Constants & Colors
# ---------------------------------------------------------------------------

BOARD_SIZE = 15
CELL_SIZE = 44
MARGIN = 40
BOARD_PX = MARGIN * 2 + CELL_SIZE * (BOARD_SIZE - 1)
PANEL_W = 280
WINDOW_W = BOARD_PX + PANEL_W
WINDOW_H = BOARD_PX
FPS = 60

BG_COLOR          = (18, 18, 24)
BOARD_BG          = (42, 32, 20)
BOARD_LINE        = (80, 65, 45)
BOARD_LINE_THICK  = (100, 80, 50)
STAR_COLOR        = (120, 100, 70)
BLACK_STONE       = (20, 20, 25)
BLACK_STONE_SHINE = (80, 80, 90)
WHITE_STONE       = (240, 235, 220)
WHITE_STONE_SHADE = (180, 175, 160)
LAST_MOVE_COLOR   = (255, 80, 80)
WIN_LINE_COLOR    = (255, 220, 0)
PANEL_BG          = (24, 24, 32)
PANEL_BORDER      = (50, 50, 70)
ACCENT            = (100, 180, 255)
ACCENT2           = (255, 150, 50)
TEXT_PRIMARY      = (220, 220, 230)
TEXT_SECONDARY    = (140, 140, 160)
TEXT_WIN          = (255, 220, 80)
BTN_COLOR         = (40, 40, 60)
BTN_HOVER         = (60, 60, 90)
BTN_ACTIVE        = (80, 140, 220)
BTN_TEXT          = (200, 200, 220)

STAR_POINTS = {(3,3),(3,7),(3,11),(7,3),(7,7),(7,11),(11,3),(11,7),(11,11)}

def draw_stone(surf: pygame.Surface, cx: int, cy: int, player: int, radius: int, alpha: int = 255):
    stone_surf = pygame.Surface((radius*2+2, radius*2+2), pygame.SRCALPHA)
    if player == BLACK:
        pygame.draw.circle(stone_surf, (*BLACK_STONE, alpha), (radius+1, radius+1), radius)
        pygame.draw.circle(stone_surf, (*BLACK_STONE_SHINE, alpha), (radius-2, radius-3), radius//3)
        pygame.draw.circle(stone_surf, (*BOARD_LINE, alpha), (radius+1, radius+1), radius, 1)
    else:
        pygame.draw.circle(stone_surf, (*WHITE_STONE, alpha), (radius+1, radius+1), radius)
        pygame.draw.circle(stone_surf, (*WHITE_STONE_SHADE, alpha), (radius+3, radius+4), radius//2)
        pygame.draw.circle(stone_surf, (255, 255, 255, alpha), (radius-3, radius-4), radius//4)
        pygame.draw.circle(stone_surf, (*BOARD_LINE, alpha), (radius+1, radius+1), radius, 1)
    surf.blit(stone_surf, (cx - radius - 1, cy - radius - 1))

class Button:
    def __init__(self, rect, label, value=None, toggle=False, active=False):
        self.rect = pygame.Rect(rect)
        self.label = label
        self.value = value
        self.toggle = toggle
        self.active = active
        self._hovered = False

    def draw(self, surf, font):
        color = BTN_ACTIVE if self.active else (BTN_HOVER if self._hovered else BTN_COLOR)
        pygame.draw.rect(surf, color, self.rect, border_radius=6)
        pygame.draw.rect(surf, PANEL_BORDER, self.rect, 1, border_radius=6)
        txt = font.render(self.label, True, BTN_TEXT)
        surf.blit(txt, txt.get_rect(center=self.rect.center))

    def handle_event(self, event) -> bool:
        if event.type == pygame.MOUSEMOTION:
            self._hovered = self.rect.collidepoint(event.pos)
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(event.pos):
                if self.toggle:
                    self.active = not self.active
                return True
        return False

class GomokuUI:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Gomoku AI (Pure ML Version)")
        self.screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
        self.clock = pygame.time.Clock()
        self._load_fonts()
        
        self.board = Board(BOARD_SIZE)
        self.mode = "human_vs_ai"
        
        # Biến này dùng để xác định Nhân vật chính (Người hoặc ML) cầm quân Đen
        self.human_is_black = False
        
        self.black_level = 10
        self.white_level = 10
        
        self.ai_thinking = False
        self.ai_thread = None
        self.ai_move_result = None
        self.anim_stones: list[dict] = []
        self.win_cells: list[tuple[int,int]] = []
        self.current_player = BLACK
        self.game_over = False
        self.status_msg = "Turn: ● (Black)"
        self.move_count_display = 0
        
        self.agents = {}
        self._setup_agents()
        self._build_ui()

    def _load_fonts(self):
        pygame.font.init()
        self.font_title  = pygame.font.SysFont("segoeuisemibold", 22, bold=True)
        self.font_info   = pygame.font.SysFont("segoeui", 16)
        self.font_small  = pygame.font.SysFont("segoeui", 13)
        self.font_status = pygame.font.SysFont("segoeuisemibold", 15, bold=True)
        self.font_btn    = pygame.font.SysFont("segoeui", 13)
        self.font_coord  = pygame.font.SysFont("segoeui", 11)

    def _setup_agents(self):
        if self.mode == "human_vs_ai":
            if self.human_is_black:
                self.agents[BLACK] = HumanAgent(BLACK)
                self.agents[WHITE] = MLAgent(WHITE, level=self.white_level)
            else:
                self.agents[BLACK] = MLAgent(BLACK, level=self.black_level)
                self.agents[WHITE] = HumanAgent(WHITE)
                
        elif self.mode == "ai_vs_ai": # ML vs ML
            self.agents[BLACK] = MLAgent(BLACK, level=self.black_level)
            self.agents[WHITE] = MLAgent(WHITE, level=self.white_level)
            
        elif self.mode == "ml_vs_random": # ML vs Random Bot
            if self.human_is_black: 
                # ML cầm Đen, Random cầm Trắng
                self.agents[BLACK] = MLAgent(BLACK, level=self.black_level)
                self.agents[WHITE] = RandomAgent(WHITE)
            else:
                # Random cầm Đen, ML cầm Trắng
                self.agents[BLACK] = RandomAgent(BLACK)
                self.agents[WHITE] = MLAgent(WHITE, level=self.white_level)
                
        elif self.mode == "human_vs_human":  
            self.agents[BLACK] = HumanAgent(BLACK)
            self.agents[WHITE] = HumanAgent(WHITE)

    def _build_ui(self):
        px = BOARD_PX + 10
        self.buttons: list[Button] = []
        
        # Đã cập nhật thành 4 nút Chế độ chơi
        modes = [
            ("Human vs AI", "human_vs_ai"), 
            ("AI vs AI (ML)", "ai_vs_ai"), 
            ("AI vs Random", "ml_vs_random"),
            ("Human vs Human", "human_vs_human")
        ]
        for i, (label, val) in enumerate(modes):
            btn = Button((px, 90 + i*34, PANEL_W - 20, 28), label, val, toggle=False, active=(val == self.mode))
            btn._mode_val = val
            self.buttons.append(btn)
        self._mode_btns = self.buttons[:4] # Lấy 4 nút đầu tiên

        # Khởi tạo nút Level (Tọa độ y sẽ được _draw_panel tự động tính toán lại cho chuẩn)
        for lvl in range(1, 11):
            col = (lvl - 1) % 5
            row = (lvl - 1) // 5
            btn = Button((px + col*50, 0, 44, 28), f"L{lvl}", lvl, active=(lvl == self.black_level))
            btn._side = "black"
            self.buttons.append(btn)
        self._black_lvl_btns = self.buttons[4:14]

        for lvl in range(1, 11):
            col = (lvl - 1) % 5
            row = (lvl - 1) // 5
            btn = Button((px + col*50, 0, 44, 28), f"L{lvl}", lvl, active=(lvl == self.white_level))
            btn._side = "white"
            self.buttons.append(btn)
        self._white_lvl_btns = self.buttons[14:24]

        self.btn_new   = Button((px, WINDOW_H - 110, PANEL_W-20, 34), "New Game (N)", None)
        self.btn_undo  = Button((px, WINDOW_H - 70,  PANEL_W-20, 34), "Undo Move (U)", None)
        self.buttons += [self.btn_new, self.btn_undo]

    def run(self):
        while True:
            self.clock.tick(FPS)
            self._handle_events()
            self._update()
            self._draw()

    def _handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_n: self._new_game()
                elif event.key == pygame.K_u: self._undo()
                elif event.key == pygame.K_s:
                    if self.mode in ["human_vs_ai", "ml_vs_random"]:
                        self.human_is_black = not self.human_is_black
                        self._new_game()
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                self._handle_board_click(event.pos)
                
            active_buttons = self._mode_btns + [self.btn_new, self.btn_undo]
            
            # LOGIC QUYẾT ĐỊNH ẨN/HIỆN THANH LEVEL
            show_black_lvl = (self.mode == "ai_vs_ai") or \
                             (self.mode == "human_vs_ai" and not self.human_is_black) or \
                             (self.mode == "ml_vs_random" and self.human_is_black)
                             
            show_white_lvl = (self.mode == "ai_vs_ai") or \
                             (self.mode == "human_vs_ai" and self.human_is_black) or \
                             (self.mode == "ml_vs_random" and not self.human_is_black)
            
            if show_black_lvl: active_buttons += self._black_lvl_btns
            if show_white_lvl: active_buttons += self._white_lvl_btns

            for btn in active_buttons:
                if btn.handle_event(event): 
                    self._handle_btn(btn)

    def _handle_board_click(self, pos):
        if self.game_over or self.ai_thinking: return
        if not isinstance(self.agents[self.current_player], HumanAgent): return
        mx, my = pos
        if mx >= BOARD_PX: return
        col = round((mx - MARGIN) / CELL_SIZE)
        row = round((my - MARGIN) / CELL_SIZE)
        if 0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE:
            if self.board.is_valid_move(row, col):
                self._place_stone(row, col)

    def _handle_btn(self, btn):
        if btn in self._mode_btns:
            self.mode = btn._mode_val
            for b in self._mode_btns: b.active = (b._mode_val == self.mode)
            self._new_game()
        elif hasattr(btn, '_side'):
            if btn._side == "black":
                self.black_level = btn.value
                for b in self._black_lvl_btns: b.active = (b.value == self.black_level)
            else:
                self.white_level = btn.value
                for b in self._white_lvl_btns: b.active = (b.value == self.white_level)
            if not self.game_over: self._setup_agents()
        elif btn is self.btn_new: self._new_game()
        elif btn is self.btn_undo: self._undo()

    def _place_stone(self, row, col):
        player = self.current_player
        self.board.make_move(row, col, player)
        self.anim_stones.append({"row": row, "col": col, "player": player, "t": 0})
        self.move_count_display = self.board.move_count()
        if self.board.winner != EMPTY:
            self._find_win_cells(row, col, player)
            name = "Black ●" if player == BLACK else "White ○"
            self.status_msg = f"🎉 {name} wins!"
            self.game_over = True
        elif self.board.is_draw():
            self.status_msg = "Draw!"
            self.game_over = True
        else:
            self.current_player = WHITE if player == BLACK else BLACK
            sym = "●" if self.current_player == BLACK else "○"
            side = "Black" if self.current_player == BLACK else "White"
            self.status_msg = f"Turn: {sym} ({side})"

    def _trigger_ai(self):
        if self.game_over or self.ai_thinking: return
        agent = self.agents[self.current_player]
        if isinstance(agent, HumanAgent): return
        self.ai_thinking = True
        sym = "●" if self.current_player == BLACK else "○"
        
        # Nếu là con Random Bot thì không in chữ "Thinking", chỉ in khi ML nghĩ
        if isinstance(agent, RandomAgent):
            self.status_msg = f"Random Bot is moving {sym}..."
        else:
            self.status_msg = f"AI is thinking {sym}..."
            
        board_copy = self.board.copy()
        player = self.current_player

        def _worker():
            time.sleep(0.4) # Slow-motion for observation
            move = agent.get_move(board_copy)
            self.ai_move_result = (move, player)
            self.ai_thinking = False

        self.ai_thread = threading.Thread(target=_worker, daemon=True)
        self.ai_thread.start()

    def _undo(self):
        if self.ai_thinking: return
        times = 2 if self.mode == "human_vs_ai" else 1
        for _ in range(times):
            if self.board.move_history: self.board.undo_move()
        self.game_over = False
        self.win_cells = []
        self.current_player = BLACK if self.board.move_count() % 2 == 0 else WHITE
        self.move_count_display = self.board.move_count()
        sym = "●" if self.current_player == BLACK else "○"
        side = "Black" if self.current_player == BLACK else "White"
        self.status_msg = f"Turn: {sym} ({side})"

    def _new_game(self):
        if self.ai_thinking: return
        self.board = Board(BOARD_SIZE)
        self.current_player = BLACK
        self.game_over = False
        self.win_cells = []
        self.anim_stones = []
        self.ai_move_result = None
        self.move_count_display = 0
        self.status_msg = "Turn: ● (Black)"
        self._setup_agents()

    def _find_win_cells(self, row, col, player):
        board = self.board
        for dr, dc in board.DIRECTIONS:
            cells = [(row, col)]
            for sign in (1, -1):
                r, c = row + sign*dr, col + sign*dc
                while 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE and board.grid[r][c] == player:
                    cells.append((r, c))
                    r += sign*dr; c += sign*dc
            if len(cells) >= 5:
                self.win_cells = cells
                return

    def _update(self):
        if self.ai_move_result:
            move, player = self.ai_move_result
            self.ai_move_result = None
            if move and player == self.current_player and not self.game_over:
                self._place_stone(*move)
        if not self.game_over and not self.ai_thinking and self.ai_move_result is None:
            agent = self.agents.get(self.current_player)
            if agent and not isinstance(agent, HumanAgent): self._trigger_ai()
        for s in self.anim_stones:
            s["t"] = min(1.0, s["t"] + 0.08)

    def _draw(self):
        self.screen.fill(BG_COLOR)
        self._draw_board_bg()
        self._draw_grid()
        self._draw_stones()
        self._draw_hover()
        self._draw_win_highlight()
        self._draw_panel()
        pygame.display.flip()

    def _draw_board_bg(self):
        board_rect = pygame.Rect(MARGIN - CELL_SIZE//2, MARGIN - CELL_SIZE//2, CELL_SIZE * BOARD_SIZE, CELL_SIZE * BOARD_SIZE)
        pygame.draw.rect(self.screen, BOARD_BG, board_rect, border_radius=8)
        pygame.draw.rect(self.screen, BOARD_LINE_THICK, board_rect, 2, border_radius=8)

    def _draw_grid(self):
        for i in range(BOARD_SIZE):
            x = MARGIN + i * CELL_SIZE
            y = MARGIN + i * CELL_SIZE
            pygame.draw.line(self.screen, BOARD_LINE, (x, MARGIN), (x, MARGIN + (BOARD_SIZE-1)*CELL_SIZE), 1)
            pygame.draw.line(self.screen, BOARD_LINE, (MARGIN, y), (MARGIN + (BOARD_SIZE-1)*CELL_SIZE, y), 1)
            lbl = self.font_coord.render(str(i), True, TEXT_SECONDARY)
            self.screen.blit(lbl, (x - lbl.get_width()//2, MARGIN - 22))
            self.screen.blit(lbl, (MARGIN - 22, y - lbl.get_height()//2))
        for (r, c) in STAR_POINTS:
            cx = MARGIN + c * CELL_SIZE
            cy = MARGIN + r * CELL_SIZE
            pygame.draw.circle(self.screen, STAR_COLOR, (cx, cy), 4)

    def _draw_stones(self):
        grid = self.board.grid
        anim_set = {(s["row"], s["col"]): s for s in self.anim_stones}
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                if grid[r][c] == EMPTY: continue
                cx = MARGIN + c * CELL_SIZE
                cy = MARGIN + r * CELL_SIZE
                player = grid[r][c]
                if (r, c) in anim_set:
                    t = anim_set[(r, c)]["t"]
                    radius = int(CELL_SIZE // 2 * 0.85 * t)
                    alpha = int(255 * t)
                else:
                    radius = int(CELL_SIZE // 2 * 0.85)
                    alpha = 255
                if radius > 0: draw_stone(self.screen, cx, cy, player, radius, alpha)
                if self.board.last_move == (r, c):
                    pygame.draw.circle(self.screen, LAST_MOVE_COLOR, (cx, cy), 5)

    def _draw_hover(self):
        if self.game_over or self.ai_thinking: return
        if not isinstance(self.agents.get(self.current_player), HumanAgent): return
        mx, my = pygame.mouse.get_pos()
        if mx >= BOARD_PX: return
        col = round((mx - MARGIN) / CELL_SIZE)
        row = round((my - MARGIN) / CELL_SIZE)
        if 0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE and self.board.grid[row][col] == EMPTY:
            cx = MARGIN + col * CELL_SIZE
            cy = MARGIN + row * CELL_SIZE
            surf = pygame.Surface((CELL_SIZE, CELL_SIZE), pygame.SRCALPHA)
            color = (20, 20, 25, 100) if self.current_player == BLACK else (240, 235, 220, 100)
            pygame.draw.circle(surf, color, (CELL_SIZE//2, CELL_SIZE//2), CELL_SIZE//2 - 4)
            self.screen.blit(surf, (cx - CELL_SIZE//2, cy - CELL_SIZE//2))

    def _draw_win_highlight(self):
        if not self.win_cells: return
        t = time.time()
        pulse = 0.5 + 0.5 * math.sin(t * 4)
        alpha = int(120 + 80 * pulse)
        for (r, c) in self.win_cells:
            cx = MARGIN + c * CELL_SIZE
            cy = MARGIN + r * CELL_SIZE
            surf = pygame.Surface((CELL_SIZE, CELL_SIZE), pygame.SRCALPHA)
            pygame.draw.circle(surf, (*WIN_LINE_COLOR, alpha), (CELL_SIZE//2, CELL_SIZE//2), CELL_SIZE//2 - 2)
            self.screen.blit(surf, (cx - CELL_SIZE//2, cy - CELL_SIZE//2))

    def _draw_panel(self):
        px = BOARD_PX
        panel_rect = pygame.Rect(px, 0, PANEL_W, WINDOW_H)
        pygame.draw.rect(self.screen, PANEL_BG, panel_rect)
        pygame.draw.line(self.screen, PANEL_BORDER, (px, 0), (px, WINDOW_H), 2)

        x = px + 10; y = 15
        title = self.font_title.render("🟤 Gomoku AI (Pure ML)", True, ACCENT)
        self.screen.blit(title, (x, y)); y += 30

        sep = pygame.Surface((PANEL_W - 20, 1)); sep.fill(PANEL_BORDER)
        self.screen.blit(sep, (x, y)); y += 10

        col = TEXT_WIN if self.game_over else TEXT_PRIMARY
        status = self.font_status.render(self.status_msg, True, col)
        self.screen.blit(status, (x, y)); y += 22

        moves_txt = self.font_info.render(f"Moves: {self.move_count_display}", True, TEXT_SECONDARY)
        self.screen.blit(moves_txt, (x, y)); y += 28
        self.screen.blit(sep, (x, y)); y += 10

        mode_lbl = self.font_small.render("GAME MODE", True, ACCENT)
        self.screen.blit(mode_lbl, (x, y)); y += 20
        
        # Vẽ 4 nút chế độ chơi
        for btn in self._mode_btns:
            btn.rect.topleft = (x, y)
            btn.draw(self.screen, self.font_btn)
            y += 34
            
        y += 6
        self.screen.blit(sep, (x, y)); y += 10
        show_black_lvl = (self.mode == "ai_vs_ai") or \
                         (self.mode == "human_vs_ai" and not self.human_is_black) or \
                         (self.mode == "ml_vs_random" and self.human_is_black)
                         
        show_white_lvl = (self.mode == "ai_vs_ai") or \
                         (self.mode == "human_vs_ai" and self.human_is_black) or \
                         (self.mode == "ml_vs_random" and not self.human_is_black)

        if show_black_lvl:
            bl_lbl = self.font_small.render("● BLACK (ML Level)", True, TEXT_SECONDARY)
            self.screen.blit(bl_lbl, (x, y)); y += 18
            for i, btn in enumerate(self._black_lvl_btns):
                col2 = (i % 5) * 50; row2 = (i // 5) * 34
                btn.rect.topleft = (x + col2, y + row2)
                btn.draw(self.screen, self.font_btn)
            y += 80

        if show_white_lvl:
            wl_lbl = self.font_small.render("○ WHITE (ML Level)", True, TEXT_SECONDARY)
            self.screen.blit(wl_lbl, (x, y)); y += 18
            for i, btn in enumerate(self._white_lvl_btns):
                col2 = (i % 5) * 50; row2 = (i // 5) * 34
                btn.rect.topleft = (x + col2, y + row2)
                btn.draw(self.screen, self.font_btn)
            y += 80

        self.screen.blit(sep, (x, y)); y += 10
        if self.ai_thinking:
            t = time.time()
            dots = "." * (int(t * 3) % 4)
            # Tự động điều chỉnh chữ Tùy theo việc ai đang nghĩ
            agent = self.agents.get(self.current_player)
            if isinstance(agent, RandomAgent):
                think_txt = self.font_info.render(f"Random Bot is moving{dots}", True, ACCENT2)
            else:
                think_txt = self.font_info.render(f"AI is thinking{dots}", True, ACCENT2)
            self.screen.blit(think_txt, (x, y))
        y += 25

        ctrl_lbl = self.font_small.render("CONTROLS", True, ACCENT)
        self.screen.blit(ctrl_lbl, (x, y)); y += 18
        self.btn_new.rect.topleft = (x, y)
        self.btn_new.draw(self.screen, self.font_btn)
        self.btn_undo.rect.topleft = (x, WINDOW_H - 70)
        self.btn_undo.draw(self.screen, self.font_btn)

        leg_y = WINDOW_H - 30
        leg = self.font_small.render("● Black first ○ White second [Press S: Swap]", True, TEXT_SECONDARY)
        self.screen.blit(leg, (x, leg_y))

def launch():
    ui = GomokuUI()
    ui.run()

if __name__ == "__main__":
    launch()