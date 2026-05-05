import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')
import os
output_folder = "outputs"
os.makedirs(output_folder, exist_ok=True)

print("=" * 55)
print("   IPL PLAYER PERFORMANCE ANALYZER")
print("=" * 55)


ball_df = pd.read_csv("ipl_match_ball_by_ball_data.csv", low_memory=False)
match_df = pd.read_csv("ipl_match_info_data.csv", low_memory=False)

print(f"\nBall-by-ball rows : {len(ball_df)}")
print(f"Match info rows   : {len(match_df)}")


ball_df.drop_duplicates(inplace=True)

ball_df["runs_off_bat"] = pd.to_numeric(ball_df["runs_off_bat"], errors="coerce").fillna(0)
ball_df["extras"]       = pd.to_numeric(ball_df["extras"],       errors="coerce").fillna(0)
ball_df["wides"]        = pd.to_numeric(ball_df["wides"],        errors="coerce").fillna(0)
ball_df["noballs"]      = pd.to_numeric(ball_df["noballs"],      errors="coerce").fillna(0)

ball_df["is_wicket"] = 0
ball_df.loc[ball_df["wicket_type"].notna(), "is_wicket"] = 1

bowler_wicket_types = ["bowled", "caught", "lbw", "stumped", "caught and bowled", "hit wicket"]
ball_df["bowler_wicket"] = 0
ball_df.loc[ball_df["wicket_type"].isin(bowler_wicket_types), "bowler_wicket"] = 1

ball_df["is_legal"] = 0
ball_df.loc[(ball_df["wides"] == 0) & (ball_df["noballs"] == 0), "is_legal"] = 1

print("\nData cleaned!")


batting_runs        = ball_df.groupby("striker")["runs_off_bat"].sum()
batting_balls       = ball_df.groupby("striker")["is_legal"].sum()
batting_dismissals  = ball_df.groupby("striker")["is_wicket"].sum()

batting_fours = ball_df[ball_df["runs_off_bat"] == 4].groupby("striker")["runs_off_bat"].count()
batting_sixes = ball_df[ball_df["runs_off_bat"] == 6].groupby("striker")["runs_off_bat"].count()

batting = pd.DataFrame({
    "player":     batting_runs.index,
    "runs":       batting_runs.values,
    "balls_faced": batting_balls.values,
    "fours":      batting_fours.reindex(batting_runs.index, fill_value=0).values,
    "sixes":      batting_sixes.reindex(batting_runs.index, fill_value=0).values,
    "dismissals": batting_dismissals.values,
})

batting["strike_rate"] = (batting["runs"] / batting["balls_faced"].replace(0, 1) * 100).round(2)
batting["batting_avg"] = (batting["runs"] / batting["dismissals"].replace(0, 1)).round(2)

batting = batting[batting["runs"] >= 100].reset_index(drop=True)

print(f"\nBatters found : {len(batting)}")


bowling_balls    = ball_df.groupby("bowler")["is_legal"].sum()
bowling_wickets  = ball_df.groupby("bowler")["bowler_wicket"].sum()
bowling_runs     = ball_df.groupby("bowler")["runs_off_bat"].sum()

bowling = pd.DataFrame({
    "player":       bowling_balls.index,
    "legal_balls":  bowling_balls.values,
    "wickets":      bowling_wickets.values,
    "runs_conceded": bowling_runs.values,
})

bowling["overs"]       = (bowling["legal_balls"] / 6).round(1)
bowling["economy"]     = (bowling["runs_conceded"] / bowling["overs"].replace(0, 1)).round(2)
bowling["bowling_avg"] = (bowling["runs_conceded"] / bowling["wickets"].replace(0, 1)).round(2)

bowling = bowling[bowling["wickets"] >= 10].reset_index(drop=True)

print(f"Bowlers found  : {len(bowling)}")


bat_score = (
    batting["runs"].values        * 0.4 +
    batting["strike_rate"].values * 0.3 +
    batting["batting_avg"].values * 0.3
)
bat_norm = (bat_score / bat_score.max()) * 100
batting["batting_score"] = bat_norm.round(2)

bowl_score = (
    bowling["wickets"].values     * 5 -
    bowling["economy"].values     * 2 -
    bowling["bowling_avg"].values * 0.5
)
bowl_score = np.maximum(bowl_score, 0)
bowl_norm  = (bowl_score / bowl_score.max()) * 100
bowling["bowling_score"] = bowl_norm.round(2)

bowling_small = bowling[["player", "bowling_score", "wickets", "economy"]]
combined = pd.merge(batting, bowling_small, on="player", how="left")
combined = combined.fillna(0)

combined["performance_index"] = (
    combined["batting_score"] * 0.6 +
    combined["bowling_score"] * 0.4
).round(2)

combined = combined.sort_values("performance_index", ascending=False).reset_index(drop=True)

print(f"\nTop PI : {combined['performance_index'].max()}")
print(f"Avg PI : {combined['performance_index'].mean():.1f}")

top10 = combined.head(10)

print("\n  TOP 10 PLAYERS BY PERFORMANCE INDEX:")
print("  " + "-" * 60)
for i, row in top10.iterrows():
    print(f"  #{i+1:2d}  {row['player']:<20}  PI={row['performance_index']:5.1f}"
          f"  Runs={int(row['runs']):5}  SR={row['strike_rate']:6.1f}"
          f"  Wkts={int(row['wickets']):3}")


COLORS = ["#2196F3", "#4CAF50", "#FF5722", "#9C27B0",
          "#00BCD4", "#FF9800", "#E91E63", "#607D8B",
          "#8BC34A","#795548"]

plt.style.use('seaborn-v0_8-whitegrid')

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle("IPL Player Performance Analyzer — Dashboard",
             fontsize=18, fontweight='bold', y=0.98)
fig.subplots_adjust(hspace=0.4, wspace=0.35)

ax1 = axes[0][0]
bars = ax1.barh(top10["player"], top10["performance_index"], color=COLORS, edgecolor='white')
ax1.set_xlabel("Performance Index (0–100)")
ax1.set_title("Top 10 Players — Performance Index", fontweight='bold')
ax1.invert_yaxis()
for bar, val in zip(bars, top10["performance_index"]):
    ax1.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
             f'{val:.1f}', va='center', fontsize=8)

ax2 = axes[0][1]
top20 = combined.head(20)
ax2.scatter(top20["strike_rate"], top20["runs"],
            s=top20["performance_index"] * 5,
            c=range(len(top20)), cmap='tab20', alpha=0.8, edgecolors='white')
for idx in range(len(top20)):
    row = top20.iloc[idx]
    last_name = row["player"].split()[-1]
    ax2.annotate(last_name, (row["strike_rate"], row["runs"]),
                 xytext=(4, 3), textcoords="offset points", fontsize=6)
ax2.set_xlabel("Strike Rate")
ax2.set_ylabel("Total Runs")
ax2.set_title("Strike Rate vs Runs\n(bubble = Performance Index)", fontweight='bold')

ax3 = axes[1][0]
top_runs = combined.nlargest(10, "runs")
last_names = [name.split()[-1] for name in top_runs["player"]]
ax3.bar(last_names, top_runs["runs"], color=COLORS, edgecolor='white')
ax3.set_title("Top 10 Run Scorers (All Time)", fontweight='bold')
ax3.set_ylabel("Total Runs")
ax3.tick_params(axis='x', rotation=45)
for i, val in enumerate(top_runs["runs"]):
    ax3.text(i, val + 20, str(val), ha='center', fontsize=7, fontweight='bold')

ax4 = axes[1][1]
top_wkts = bowling.nlargest(10, "wickets")
last_names_bowl = [name.split()[-1] for name in top_wkts["player"]]
ax4.bar(last_names_bowl, top_wkts["wickets"], color=COLORS, edgecolor='white')
ax4.set_title("Top 10 Wicket Takers (All Time)", fontweight='bold')
ax4.set_ylabel("Wickets")
ax4.tick_params(axis='x', rotation=45)
for i, val in enumerate(top_wkts["wickets"]):
    ax4.text(i, val + 0.5, str(val), ha='center', fontsize=7, fontweight='bold')

plt.savefig("outputs/dashboard.png", dpi=150, bbox_inches='tight')
plt.close()
print("\n  [saved] dashboard.png")


season_runs = ball_df.groupby(["striker", "season"])["runs_off_bat"].sum().reset_index()

top15_batters = combined.head(15)["player"].tolist()
season_runs   = season_runs[season_runs["striker"].isin(top15_batters)]

pivot = season_runs.pivot_table(index="striker", columns="season",
                                values="runs_off_bat", fill_value=0)

fig2, ax = plt.subplots(figsize=(14, 7))
im = ax.imshow(pivot.values, aspect='auto', cmap='YlOrRd')
ax.set_xticks(range(len(pivot.columns)))
ax.set_xticklabels(pivot.columns, fontsize=9, rotation=45)
ax.set_yticks(range(len(pivot.index)))
ax.set_yticklabels(pivot.index, fontsize=9)
ax.set_title("Season-wise Runs — Top 15 Batters", fontsize=14, fontweight='bold', pad=15)
plt.colorbar(im, ax=ax, label="Runs")
for i in range(len(pivot.index)):
    for j in range(len(pivot.columns)):
        val = pivot.values[i, j]
        if val > 0:
            text_color = 'white' if val >= 400 else 'black'
            ax.text(j, i, str(int(val)), ha='center', va='center',
                    fontsize=7, color=text_color)
plt.tight_layout()
plt.savefig("outputs/heatmap.png", dpi=150, bbox_inches='tight')
plt.close()
print("  [saved] heatmap.png")


fig3, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13, 5))
fig3.suptitle("Bowling Analysis", fontsize=14, fontweight='bold')

top5_bowl = bowling.nlargest(10, "wickets").head(5)
top5_names = [name.split()[-1] for name in top5_bowl["player"]]

ax_a.bar(top5_names, top5_bowl["wickets"], color=COLORS[:5], edgecolor='white')
ax_a.set_title("Top 5 Wicket Takers", fontweight='bold')
ax_a.set_ylabel("Wickets")
for i, val in enumerate(top5_bowl["wickets"]):
    ax_a.text(i, val + 0.5, str(val), ha='center', fontsize=9, fontweight='bold')

ax_b.bar(top5_names, top5_bowl["economy"], color=COLORS[5:10], edgecolor='white')
ax_b.set_title("Economy Rate — Top 5 Bowlers", fontweight='bold')
ax_b.set_ylabel("Economy Rate (runs/over)")
avg_eco = top5_bowl["economy"].mean()
ax_b.axhline(y=avg_eco, color='red', linestyle='--', linewidth=1.5, label=f'Avg: {avg_eco:.1f}')
ax_b.legend()
for i, val in enumerate(top5_bowl["economy"]):
    ax_b.text(i, val + 0.05, f'{val:.1f}', ha='center', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig("outputs/bowling_analysis.png", dpi=150, bbox_inches='tight')
plt.close()
print("  [saved] bowling_analysis.png")


print("\n" + "=" * 55)
print("  ALL-TIME IPL BEST XI  (by Performance Index)")
print("=" * 55)

best_xi = combined.head(11).reset_index(drop=True)
roles = ["Opener", "Opener", "Top Order", "Top Order", "Middle Order",
         "Middle Order / WK", "All-Rounder", "All-Rounder",
         "Spinner", "Pacer", "Pacer"]

for i, row in best_xi.iterrows():
    print(f"  {i+1:2d}. {row['player']:<22} "
          f"PI={row['performance_index']:5.1f}  "
          f"Runs={int(row['runs']):5}  "
          f"Wkts={int(row['wickets']):3}  "
          f"Role: {roles[i]}")

print("=" * 55)
print("\nAll charts saved in: outputs/ipl_analyzer/")
print("dashboard.png  |  heatmap.png  |  bowling_analysis.png")
