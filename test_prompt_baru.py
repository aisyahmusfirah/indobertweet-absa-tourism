import pandas as pd
from sklearn.metrics import cohen_kappa_score
from src.labeling import label_with_gemini

audit = pd.read_csv("data/labeled/audit_sample_15pct_done.csv")
test_in = "data/labeled/audit_test_input.csv"
test_out = "data/labeled/audit_test_new_prompt.csv"

# Kirim kolom teksnya saja supaya tidak bentrok/duplikat nama kolom label
audit[["comment_normalized"]].to_csv(test_in, index=False)

new_df = label_with_gemini(input_path=test_in, output_path=test_out)

all_m, all_l = [], []
for a in ["Atraksi", "Amenitas", "Aksesibilitas", "Harga"]:
    m = audit[f"{a}_manual"].astype(str).str.strip()
    l = new_df[a].astype(str).str.strip()
    print(f"\n=== {a} (kappa baru={cohen_kappa_score(m, l):.3f}) ===")
    print(pd.crosstab(m, l, rownames=["Manual"], colnames=["Gemini_Baru"]))
    all_m.extend(m.tolist())
    all_l.extend(l.tolist())

print(f"\nKappa Total Baru: {cohen_kappa_score(all_m, all_l):.4f}")