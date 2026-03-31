from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

DATA_PATH = Path("resources/dataset.csv")
REPORTS_DIR = Path("reports")


def main() -> None:
    # Création du dossier reports si nécessaire
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # Chargement du dataset
    df = pd.read_csv(DATA_PATH)

    # Colonnes
    feature_cols = [f"c{i}_{p}" for i in range(9) for p in ("x", "o")]
    target_cols = ["x_wins", "is_draw"]

    # =========================================================
    # 1. INFOS GÉNÉRALES
    # =========================================================
    print("===== INFOS GÉNÉRALES =====")
    print("Shape :", df.shape)

    print("\nAperçu du dataset :")
    print(df.head())

    # =========================================================
    # 2. DISTRIBUTION DES CIBLES
    # =========================================================
    print("\n===== DISTRIBUTION DES CIBLES =====")

    print("\nNombre d'exemples :")
    print(df[target_cols].sum())

    print("\nProportions :")
    proportions = df[target_cols].mean()
    print(proportions)

    # Analyse de l'équilibre
    print("\n===== ANALYSE ÉQUILIBRE =====")
    for col in target_cols:
        ratio = proportions[col]
        if 0.4 <= ratio <= 0.6:
            print(f"{col} est relativement équilibré (ratio = {ratio:.2f})")
        else:
            print(f"{col} est déséquilibré (ratio = {ratio:.2f})")

    # Graphique distribution
    plt.figure(figsize=(6, 4))
    proportions.plot(kind="bar")
    plt.title("Distribution des cibles")
    plt.ylabel("Proportion")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "target_distribution.png", dpi=150)
    plt.show()

    # =========================================================
    # 3. CASE LA PLUS OCCUPÉE PAR X DANS LES VICTOIRES
    # =========================================================
    print("\n===== ANALYSE DES CASES (X gagne) =====")

    winning_states = df[df["x_wins"] == 1].copy()
    x_cols = [f"c{i}_x" for i in range(9)]

    x_occupation = winning_states[x_cols].mean().sort_values(ascending=False)

    print("\nOccupation moyenne des cases par X (victoires) :")
    print(x_occupation)

    best_cell = x_occupation.index[0]
    print(
        f"\nCase la plus fréquente : {best_cell} "
        f"(proportion = {x_occupation.iloc[0]:.4f})"
    )

    # Graphique
    plt.figure(figsize=(10, 5))
    x_occupation.plot(kind="bar")
    plt.title("Occupation des cases par X (états gagnants)")
    plt.xlabel("Case")
    plt.ylabel("Proportion")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "x_occupation_winning_states.png", dpi=150)
    plt.show()

    # =========================================================
    # 4. CORRÉLATION
    # =========================================================
    print("\n===== CORRÉLATION =====")

    corr_df = df[feature_cols + target_cols].corr(numeric_only=True)

    # Heatmap globale
    plt.figure(figsize=(18, 12))
    sns.heatmap(corr_df, cmap="coolwarm", center=0)
    plt.title("Matrice de corrélation (features + cibles)")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "correlation_heatmap.png", dpi=150)
    plt.show()

    # Corrélation spécifique avec x_wins
    print("\nTop corrélations avec x_wins :")
    print(corr_df["x_wins"].sort_values(ascending=False).head(10))

    # Corrélation spécifique avec is_draw
    print("\nTop corrélations avec is_draw :")
    print(corr_df["is_draw"].sort_values(ascending=False).head(10))

    # =========================================================
    # 5. SAUVEGARDE RÉSUMÉ
    # =========================================================
    summary = {
        "nb_lignes": len(df),
        "nb_colonnes": df.shape[1],
        "x_wins_count": int(df["x_wins"].sum()),
        "draw_count": int(df["is_draw"].sum()),
        "x_wins_ratio": float(df["x_wins"].mean()),
        "draw_ratio": float(df["is_draw"].mean()),
        "most_important_cell_for_x": best_cell,
    }

    summary_df = pd.DataFrame([summary])
    summary_df.to_csv(REPORTS_DIR / "eda_summary.csv", index=False)

    print("\nRésumé sauvegardé dans reports/eda_summary.csv")


if __name__ == "__main__":
    main()