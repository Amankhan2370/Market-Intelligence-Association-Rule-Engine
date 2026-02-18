"""
Association Rule Mining with Apriori.

Loads data from data/dataset.csv, preprocesses, runs Apriori across
27 hyperparameter combinations, selects one combination (20-50 rules,
highest average lift), saves rules and generates visualizations.
"""

from pathlib import Path

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
# -----------------------------------------------------------------------------
# Constants (no magic numbers in logic)
# -----------------------------------------------------------------------------
DATA_DIR = Path(__file__).resolve().parent / "data"
OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
DATASET_PATH = DATA_DIR / "dataset.csv"

MIN_SUPPORT_VALUES = [0.05, 0.1, 0.4]
MIN_CONFIDENCE_VALUES = [0.70, 0.85, 0.95]
MIN_LIFT_VALUES = [1.1, 1.5, 4]
RULE_COUNT_MIN = 20
RULE_COUNT_MAX = 50
TOP_N_RULES = 20

# Age bin edges (years) and labels for binning
AGE_BIN_EDGES = [0, 2, 6, 12, 18, 100]
AGE_BIN_LABELS = ["0-2", "2-6", "6-12", "12-18", "18+"]


def load_and_preprocess(data_path: Path) -> pd.DataFrame:
    """
    Load CSV, bin age, drop missing values, one-hot encode categoricals,
    and return a transaction-style DataFrame suitable for mlxtend Apriori.

    Parameters
    ----------
    data_path : Path
        Path to dataset.csv.

    Returns
    -------
    pd.DataFrame
        One-hot encoded transaction matrix (boolean); each row is a
        transaction, each column an item.
    """
    df = pd.read_csv(data_path)

    # Age binning
    df["Age_bin"] = pd.cut(
        df["Age"],
        bins=AGE_BIN_EDGES,
        labels=AGE_BIN_LABELS,
        include_lowest=True,
        right=False,
    )

    # Drop rows with missing values (including any invalid age bins)
    df = df.dropna()

    # Categorical columns to one-hot encode (excluding numeric Age)
    categorical_cols = ["Sex", "Decade", "Gram_ID", "Age_bin"]
    # Antibiotic columns are TRUE/FALSE; treat as categorical for one-hot
    antibiotic_cols = [
        "Amikacin", "Ampicillin", "Cefazolin", "Chloramphenicol",
        "Enrofloxacin", "Erythromycin", "Gentamicin", "Imipenem",
        "Oxacillin", "Penicillin", "Rifampin", "Tetracycline",
        "Ticarcillin", "Ticarcillin-clavulanic", "Trimethoprim-Sulfamethoxazole",
    ]
    # Normalize boolean-like strings to actual booleans for consistency
    for col in antibiotic_cols:
        if col in df.columns:
            df[col] = df[col].map(lambda x: str(x).upper() == "TRUE")

    # One-hot encode categorical columns
    dummies_list = []
    for col in categorical_cols:
        dummies = pd.get_dummies(df[col], prefix=col, dtype=bool)
        dummies_list.append(dummies)
    for col in antibiotic_cols:
        if col in df.columns:
            dummies = pd.get_dummies(df[col], prefix=col, dtype=bool)
            dummies_list.append(dummies)

    transaction_df = pd.concat(dummies_list, axis=1)
    return transaction_df


def run_apriori_and_rules(
    transaction_df: pd.DataFrame,
    min_support: float,
    min_confidence: float,
    min_lift: float,
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """
    Run Apriori for frequent itemsets, then generate association rules
    filtered by support, confidence, and lift.

    Parameters
    ----------
    transaction_df : pd.DataFrame
        Transaction matrix (boolean).
    min_support, min_confidence, min_lift : float
        Thresholds for itemsets and rules.

    Returns
    -------
    tuple of (frequent_itemsets, rules_df, num_rules)
    """
    frequent_itemsets = apriori(
        transaction_df,
        min_support=min_support,
        use_colnames=True,
    )
    if frequent_itemsets.empty:
        return frequent_itemsets, pd.DataFrame(), 0

    rules_df = association_rules(
        frequent_itemsets,
        metric="confidence",
        min_threshold=min_confidence,
    )
    if rules_df.empty:
        return frequent_itemsets, rules_df, 0

    # Filter by lift
    rules_df = rules_df[rules_df["lift"] >= min_lift].copy()
    return frequent_itemsets, rules_df, len(rules_df)


def select_hyperparameters(results: list[dict]) -> dict | None:
    """
    From the 27 combination results, pick one that yields rule count
    in [RULE_COUNT_MIN, RULE_COUNT_MAX]. If multiple, choose highest
    average lift.

    Parameters
    ----------
    results : list of dict
        Each dict has keys: min_support, min_confidence, min_lift,
        num_rules, rules_df, (and optionally avg_lift).

    Returns
    -------
    dict or None
        The selected result dict, or None if no combination qualifies.
    """
    for r in results:
        if r["rules_df"] is not None and not r["rules_df"].empty:
            r["avg_lift"] = r["rules_df"]["lift"].mean()
        else:
            r["avg_lift"] = 0.0

    valid = [
        r for r in results
        if RULE_COUNT_MIN <= r["num_rules"] <= RULE_COUNT_MAX
    ]
    if not valid:
        return None
    return max(valid, key=lambda x: x["avg_lift"])


def save_selected_rules(rules_df: pd.DataFrame, out_path: Path) -> None:
    """Save selected association rules to CSV."""
    # Convert frozenset columns to readable strings for CSV
    out = rules_df.copy()
    for col in ["antecedents", "consequents"]:
        if col in out.columns:
            out[col] = out[col].apply(lambda x: ", ".join(sorted(x)))
    out.to_csv(out_path, index=False)


def plot_support_bar(rules_df: pd.DataFrame, out_path: Path) -> None:
    """Bar plot of support for top TOP_N_RULES rules."""
    import matplotlib.pyplot as plt

    top = rules_df.nlargest(TOP_N_RULES, "support")
    labels = [f"R{i+1}" for i in range(len(top))]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(labels, top["support"].values, color="steelblue", edgecolor="navy", alpha=0.8)
    ax.set_xlabel("Rule (top 20 by support)")
    ax.set_ylabel("Support")
    ax.set_title("Support of Top 20 Rules")
    ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_confidence_bar(rules_df: pd.DataFrame, out_path: Path) -> None:
    """Bar plot of confidence for top TOP_N_RULES rules."""
    import matplotlib.pyplot as plt

    top = rules_df.nlargest(TOP_N_RULES, "confidence")
    labels = [f"R{i+1}" for i in range(len(top))]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(labels, top["confidence"].values, color="darkgreen", edgecolor="black", alpha=0.8)
    ax.set_xlabel("Rule (top 20 by confidence)")
    ax.set_ylabel("Confidence")
    ax.set_title("Confidence of Top 20 Rules")
    ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_lift_bar(rules_df: pd.DataFrame, out_path: Path) -> None:
    """Bar plot of lift for top TOP_N_RULES rules."""
    import matplotlib.pyplot as plt

    top = rules_df.nlargest(TOP_N_RULES, "lift")
    labels = [f"R{i+1}" for i in range(len(top))]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(labels, top["lift"].values, color="coral", edgecolor="darkred", alpha=0.8)
    ax.set_xlabel("Rule (top 20 by lift)")
    ax.set_ylabel("Lift")
    ax.set_title("Lift of Top 20 Rules")
    ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_scatter_support_confidence_lift(rules_df: pd.DataFrame, out_path: Path) -> None:
    """Scatter: support (x), confidence (y), bubble size proportional to lift."""
    import matplotlib.pyplot as plt

    # Scale bubble size for visibility (e.g. lift * scale)
    scale = 100
    sizes = (rules_df["lift"].values * scale).clip(50, 800)
    fig, ax = plt.subplots(figsize=(10, 8))
    sc = ax.scatter(
        rules_df["support"],
        rules_df["confidence"],
        s=sizes,
        alpha=0.6,
        c=rules_df["lift"],
        cmap="viridis",
        edgecolors="black",
        linewidths=0.5,
    )
    ax.set_xlabel("Support")
    ax.set_ylabel("Confidence")
    ax.set_title("Support vs Confidence (bubble size ∝ Lift)")
    plt.colorbar(sc, ax=ax, label="Lift")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def print_summary_table(results: list[dict]) -> None:
    """Print a summary table of all 27 hyperparameter combinations."""
    rows = []
    for r in results:
        rows.append({
            "min_sup": r["min_support"],
            "min_conf": r["min_confidence"],
            "min_lift": r["min_lift"],
            "num_rules": r["num_rules"],
        })
    table = pd.DataFrame(rows)
    print("\n--- Summary: 27 hyperparameter combinations ---")
    print(table.to_string(index=False))
    print()


def main() -> None:
    """Pipeline: load → preprocess → mine 27 combos → select one → save → plot."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Load and preprocess
    transaction_df = load_and_preprocess(DATASET_PATH)

    # 2) Run all 27 combinations
    results = []
    for min_sup in MIN_SUPPORT_VALUES:
        for min_conf in MIN_CONFIDENCE_VALUES:
            for min_lift in MIN_LIFT_VALUES:
                _, rules_df, num_rules = run_apriori_and_rules(
                    transaction_df, min_sup, min_conf, min_lift
                )
                results.append({
                    "min_support": min_sup,
                    "min_confidence": min_conf,
                    "min_lift": min_lift,
                    "num_rules": num_rules,
                    "rules_df": rules_df.copy() if not rules_df.empty else None,
                })

    print_summary_table(results)

    # 3) Select one combination (20–50 rules, highest avg lift)
    selected = select_hyperparameters(results)
    if selected is None:
        raise ValueError(
            f"No combination produced between {RULE_COUNT_MIN} and {RULE_COUNT_MAX} rules. "
            "Adjust RULE_COUNT_MIN/MAX or hyperparameter grids."
        )

    print("--- Selected hyperparameters ---")
    print(
        f"min_support={selected['min_support']}, "
        f"min_confidence={selected['min_confidence']}, "
        f"min_lift={selected['min_lift']}"
    )
    print(f"Number of rules: {selected['num_rules']}, Average lift: {selected['avg_lift']:.4f}\n")

    rules_df = selected["rules_df"]

    # Save selected hyperparameters and rules
    with open(OUTPUTS_DIR / "selected_hyperparameters.txt", "w") as f:
        f.write(
            f"min_support={selected['min_support']}\n"
            f"min_confidence={selected['min_confidence']}\n"
            f"min_lift={selected['min_lift']}\n"
            f"num_rules={selected['num_rules']}\n"
            f"avg_lift={selected['avg_lift']:.4f}\n"
        )
    save_selected_rules(rules_df, OUTPUTS_DIR / "selected_rules.csv")

    # 4) Visualizations
    plot_support_bar(rules_df, OUTPUTS_DIR / "support_plot.png")
    plot_confidence_bar(rules_df, OUTPUTS_DIR / "confidence_plot.png")
    plot_lift_bar(rules_df, OUTPUTS_DIR / "lift_plot.png")
    plot_scatter_support_confidence_lift(rules_df, OUTPUTS_DIR / "scatter_plot.png")


if __name__ == "__main__":
    main()
