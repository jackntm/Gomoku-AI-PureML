import time
import sys
import os
import matplotlib.pyplot as plt
from board import Board, BLACK, WHITE, EMPTY
from agents import MLAgent, RandomAgent

def play_game(agent_black, agent_white, verbose=False):
    board = Board(15)
    agents = {BLACK: agent_black, WHITE: agent_white}
    turn = BLACK
    
    while not board.is_terminal():
        move = agents[turn].get_move(board)
        if move is None: break
        board.make_move(move[0], move[1], turn)
        turn = WHITE if turn == BLACK else BLACK
        
    return board.winner, board.move_count(), board

def run_benchmark():
    print("="*85)
    print("   BENCHMARK REPORT: ML AGENT (LEVEL 1-10) VS RANDOM AGENT")
    print("   (Each level plays 10 games: 5 as First/Black, 5 as Second/White)")
    print("="*85)
    print(f"{'Level':<8} | {'ML First (Black)':<20} | {'ML Second (White)':<20} | {'Total Wins':<11} | {'Avg Moves'}")
    print("-" * 85)

    levels = list(range(1, 11))
    avg_moves_list = []

    for level in levels:
        # Báo tiến độ để bác không tưởng máy bị treo
        print(f"\r[*] Processing Level {level} (10 games)... Please wait!   ", end='', flush=True)
        
        sys.stdout = open(os.devnull, 'w', encoding='utf-8')
        ml_black = MLAgent(BLACK, level=level)
        ml_white = MLAgent(WHITE, level=level)
        sys.stdout = sys.__stdout__
        
        random_black = RandomAgent(BLACK)
        random_white = RandomAgent(WHITE)

        ml_wins = 0
        total_moves_won = 0

        # Test 5 games ML goes FIRST
        black_wins = 0
        for _ in range(5):
            winner, moves, _ = play_game(ml_black, random_white)
            if winner == BLACK:
                black_wins += 1
                ml_wins += 1
                total_moves_won += moves

        # Test 5 games ML goes SECOND
        white_wins = 0
        for _ in range(5):
            winner, moves, _ = play_game(random_black, ml_white)
            if winner == WHITE:
                white_wins += 1
                ml_wins += 1
                total_moves_won += moves

        avg_moves = total_moves_won / ml_wins if ml_wins > 0 else 0
        avg_moves_list.append(avg_moves)
        
        # In đè lên dòng Processing
        print(f"\rLevel {level:<3} | Wins: {black_wins}/5 games       | Wins: {white_wins}/5 games       | {ml_wins}/10 games | {avg_moves:.1f} moves   ")

    print("="*85)
    
    # ---------------------------------------------------------
    # 1. VISUALIZE WITH MATPLOTLIB
    # ---------------------------------------------------------
    plt.figure(figsize=(10, 6))
    plt.plot(levels, avg_moves_list, marker='o', linestyle='-', color='red', linewidth=2, markersize=8)
    plt.title('Pure ML Agent Efficiency by Level\n(Defeating Random Bot)', fontsize=14, fontweight='bold')
    plt.xlabel('AI Level (from 1 to 10)', fontsize=12)
    plt.ylabel('Average Moves to Win', fontsize=12)
    plt.xticks(levels)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    for i, v in enumerate(avg_moves_list):
        plt.text(levels[i], v + 0.5, f"{v:.1f}", ha='center', fontsize=10)

    plt.savefig('ml_evaluation_chart.png', dpi=300, bbox_inches='tight')
    print("\n[+] Chart exported successfully to: ml_evaluation_chart.png")
    # ---------------------------------------------------------
    # 2. INTERNAL SHOWDOWN: PURE ML VS RANDOM BOT
    # ---------------------------------------------------------
    print("\n[*] INTERNAL SHOWDOWN: PURE ML (Level 10) VS RANDOM BOT")
    sys.stdout = open(os.devnull, 'w', encoding='utf-8')
    ml10_agent = MLAgent(BLACK, level=10)   # ML cầm Đen (Đi trước)
    random_agent = RandomAgent(WHITE)       # Random cầm Trắng (Đi sau)
    sys.stdout = sys.__stdout__
    
    # Tạo ván cờ mới và lấy lịch sử nước đi
    board = Board(15)
    agents = {BLACK: ml10_agent, WHITE: random_agent}
    turn = BLACK
    move_history_log = []
    
    while not board.is_terminal():
        move = agents[turn].get_move(board)
        if move is None: break
        board.make_move(move[0], move[1], turn)
        
        # Ghi log nước đi
        player_name = "ML (L10) " if turn == BLACK else "Random   "
        symbol = "X" if turn == BLACK else "O"
        move_history_log.append(f"Move {board.move_count():02d} | {player_name} [{symbol}] -> (Row: {move[0]:02d}, Col: {move[1]:02d})")
        
        turn = WHITE if turn == BLACK else BLACK
    
    # Xác định người thắng
    if board.winner == BLACK:
        winner_name = "Pure ML (Level 10 - Black 'X')"
    elif board.winner == WHITE:
        winner_name = "Random Bot (White 'O')"
    else:
        winner_name = "DRAW"
        
    print(f"\n=> Match Result: {winner_name} dominates and wins after {board.move_count()} moves!\n")
    print("=> Move History:")
    for log in move_history_log:
        print(f"   {log}")
        
    print("\n=> Final Board State:")
    # In bàn cờ có căn lề cho đẹp
    symbols = {EMPTY: ".", BLACK: "X", WHITE: "O"}
    
    # In Header cột (0-14)
    header = "   " + " ".join([f"{i%10}" for i in range(15)])
    print(header)
    
    for r in range(15):
        row_str = " ".join(symbols[board.grid[r][c]] for c in range(15))
        print(f"{r:02d} {row_str}")
        
    print("\n(Note: You can clearly see the ML Agent building a 5-in-a-row trap, while the Random Bot scatters pieces aimlessly.)")
if __name__ == "__main__":
    run_benchmark()