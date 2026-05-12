import pandas as pd

IN_CSV  = "team_roster_real_updated.csv"
OUT_CSV = "team_roster_real.csv"

def main():
    df = pd.read_csv(IN_CSV)

    # 1. 重命名列
    df = df.rename(columns={
        "pid": "player_name",
        "value_total": "v_performance"
    })

    # 2. 只保留你要的列（顺序也帮你排好）
    keep_cols = [
        "player_name",
        "pos_raw",
        "pos_gfc",
        "salary_next_m",
        "v_performance",
        "age",
        "contract_years"
    ]

    df_final = df[keep_cols].copy()

    # 3. 保存
    df_final.to_csv(OUT_CSV, index=False)

    print(f"Saved: {OUT_CSV}")
    print("Columns:", df_final.columns.tolist())
    print(df_final.head(10).to_string(index=False))

if __name__ == "__main__":
    main()
