# generator.py
from itertools import product
from functools import lru_cache
from pathlib import Path
import pandas as pd

EMPTY = 0
X = 1
O = -1

WIN_LINES = [
    (0,1,2),(3,4,5),(6,7,8),
    (0,3,6),(1,4,7),(2,5,8),
    (0,4,8),(2,4,6)
]

# -----------------------------
# Vérification du gagnant
# -----------------------------
def check_winner(board):
    for a,b,c in WIN_LINES:
        s = board[a] + board[b] + board[c]
        if s == 3:
            return X
        if s == -3:
            return O
    if EMPTY not in board:
        return 0
    return None


# -----------------------------
# Vérifier état valide (tour de X)
# -----------------------------
def is_valid_x_turn(board):
    return (
        board.count(X) == board.count(O)
        and check_winner(board) is None
    )


# -----------------------------
# Minimax + Alpha-Bêta
# -----------------------------
@lru_cache(maxsize=None)
def minimax(board_tuple, player, alpha=-2, beta=2):
    board = list(board_tuple)
    result = check_winner(board)

    if result is not None:
        return result

    if player == X:
        best = -2
        for i in range(9):
            if board[i] == EMPTY:
                board[i] = X
                score = minimax(tuple(board), O, alpha, beta)
                board[i] = EMPTY

                best = max(best, score)
                alpha = max(alpha, best)
                if alpha >= beta:
                    break
        return best

    else:
        best = 2
        for i in range(9):
            if board[i] == EMPTY:
                board[i] = O
                score = minimax(tuple(board), X, alpha, beta)
                board[i] = EMPTY

                best = min(best, score)
                beta = min(beta, best)
                if beta <= alpha:
                    break
        return best


# -----------------------------
# Encodage 18 features (FORMAT IMPOSÉ)
# -----------------------------
def encode(board):
    row = {}

    for i in range(9):
        row[f"c{i}_x"] = 1 if board[i] == X else 0
        row[f"c{i}_o"] = 1 if board[i] == O else 0

    return row


# -----------------------------
# Génération dataset
# -----------------------------
def generate_dataset():
    rows = []

    for board in product([EMPTY, X, O], repeat=9):
        board = list(board)

        if not is_valid_x_turn(board):
            continue

        outcome = minimax(tuple(board), X)

        row = encode(board)
        row["x_wins"] = 1 if outcome == X else 0
        row["is_draw"] = 1 if outcome == 0 else 0

        rows.append(row)

    df = pd.DataFrame(rows)

    # 🔥 Ordre EXACT imposé
    columns = []
    for i in range(9):
        columns.append(f"c{i}_x")
        columns.append(f"c{i}_o")

    df = df[columns + ["x_wins", "is_draw"]]

    return df


# -----------------------------
# Sauvegarde
# -----------------------------
def main():
    Path("resources").mkdir(exist_ok=True)

    df = generate_dataset()
    df.to_csv("resources/dataset.csv", index=False)

    print("Dataset généré avec succès ✅")
    print("Nombre d'exemples :", len(df))
    print(df.head())


if __name__ == "__main__":
    main()