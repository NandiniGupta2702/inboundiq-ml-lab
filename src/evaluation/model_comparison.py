"""Rank candidates using validation only and save held-out comparison rows."""

import pandas as pd


def select_model(validation, classification):
    metric = "f1" if classification else "mae"
    return (max if classification else min)(validation, key=lambda name: validation[name][metric])


def comparison_table(validation, test, winner, baseline, selection_metric):
    return pd.DataFrame([
        {"model": name, "validation_" + selection_metric: validation[name][selection_metric],
         "selected": name == winner, "baseline": name == baseline, **scores}
        for name, scores in test.items()
    ])


def selected_model(table):
    return table.loc[table.selected, "model"].item()


def markdown_table(table, columns, *, percentages=()):
    def display(value, column):
        if pd.isna(value):
            return "—"
        if column in percentages:
            return f"{value:.2%}"
        if isinstance(value, float):
            return f"{value:,.4f}"
        return str(value)

    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    rows = [
        "| " + " | ".join(display(value, column) for column, value in zip(columns, row)) + " |"
        for row in table[list(columns)].itertuples(index=False, name=None)
    ]
    return "\n".join([header, separator, *rows])
