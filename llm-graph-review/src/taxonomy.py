"""Build taxonomy evidence matrix (shell)."""
import pandas as pd

PARADIGMS = ["Enhancer","Predictor","Alignment","KG-Augmented"]

def empty_taxonomy_table() -> pd.DataFrame:
    cols = ["Paradigm","Core Idea / Flow","Techniques","Strengths","Limitations","Reported Efficacy"]
    rows = [{"Paradigm": p, "Core Idea / Flow":"", "Techniques":"", "Strengths":"", "Limitations":"", "Reported Efficacy":""} for p in PARADIGMS]
    return pd.DataFrame(rows, columns=cols)
