import pandas as pd
from sklearn.metrics import cohen_kappa_score

audit = pd.read_csv("data/labeled/audit_sample_15pct_done.csv")
all_m, all_l = [], []

for a in ["Atraksi", "Amenitas", "Aksesibilitas", "Harga"]:
    m = audit[f"{a}_manual"].astype(str).str.strip()
    l = audit[a].astype(str).str.strip()
    print(f"\n=== {a} (kappa={cohen_kappa_score(m, l):.3f}) ===")
    print(pd.crosstab(m, l, rownames=["Manual"], colnames=["LLM_Lama"]))
    all_m.extend(m.tolist())
    all_l.extend(l.tolist())

print(f"\nKappa Total Lama: {cohen_kappa_score(all_m, all_l):.4f}")