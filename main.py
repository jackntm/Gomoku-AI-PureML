"""
main.py - Entry point for Pure ML Gomoku AI Project
"""
import sys

def main():
    try:
        from ui import launch
        launch()
    except ImportError as e:
        print(f"[ERROR] Lỗi khởi động Giao diện: {e}")
        print("Vui lòng cài đặt pygame: pip install pygame")
        sys.exit(1)

if __name__ == "__main__":
    main()