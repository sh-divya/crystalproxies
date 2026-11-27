import numpy as np
import pandas as pd
import seaborn as sns

import matplotlib
from matplotlib import pyplot as plt
from pathlib import Path

sns.set_style('whitegrid')
matplotlib.rcParams.update({'font.size': 16})
matplotlib.rcParams["mathtext.fontset"] = "stix"
matplotlib.rcParams["font.family"] = "STIXGeneral"

CSV_PATH = Path("/network/scratch/d/divya.sharma/crystals/data")
suff = "0"
atom = "0"
csv = f"perturb_lp{suff}.csv"
nbins = 500

df = pd.read_csv(CSV_PATH / csv, index_col=0)
# df = df.loc[df["MACE"]]

eform_bins = np.linspace(df["MACE"].min(), df["MACE"].max(), nbins + 1)
df.loc[:, "Eform Bin"] = np.digitize(df["MACE"], eform_bins) - 1
df["MAE"] = abs(df["MACE"] - df["DAVE"])

eform_bin_mae_mean = df.groupby("Eform Bin")["MAE"].mean()
tmp = np.zeros(nbins + 1)
tmp[eform_bin_mae_mean.index] = eform_bin_mae_mean.values
eform_bin_mae_mean = tmp

eform_bin_mae_std = df.groupby("Eform Bin")["MAE"].std()
tmp = np.zeros(nbins + 1)
tmp[eform_bin_mae_std.index] = eform_bin_mae_std.values
eform_bin_mae_std = tmp

eform_bin_count = df.groupby("Eform Bin")["MAE"].count()
tmp = np.zeros(nbins + 1)
tmp[eform_bin_count.index] = eform_bin_count.values
eform_bin_count = tmp
eform_bin_count = eform_bin_count / eform_bin_count.sum()


fig, ax = plt.subplots(2, 1, figsize=(20, 15), sharex=False)
ax[0].plot(eform_bins, eform_bin_mae_mean, color="C1", label="DAVE MAE per MACE bin")
ax[0].fill_between(
    eform_bins,
    eform_bin_mae_mean - eform_bin_mae_std,
    eform_bin_mae_mean + eform_bin_mae_std,
    alpha=0.3,
    color="C1",
)


ax[1].hist(df["MACE"], bins=nbins, alpha=0.7, label="MACE", density=True)
ax[1].hist(df["DAVE"], bins=nbins, alpha=0.7, label="DAVE", density=True)
ax[1].set_xlim(-10, 10)
ax[1].set_xlabel("Formation Energy", fontsize=24)
ax[1].legend(frameon=True, loc="upper right", fontsize=24)



# sns.despine(ax=ax[0], top=True, right=True, bottom=True, left=False)
# plt.tight_layout()
# ax[0].yaxis.set_label_coords(-0.06, 0.5)

fig.suptitle(f"Lattice Delta percentage={float(suff) / 100}; Coord Delta Magnitude={atom}")
plt.savefig(CSV_PATH / f"mae-dist-lp{suff}.pdf")

# fig = plt.figure()
# plt.hist(df["MACE"], bins=nbins, label="MACE", density=True)
# plt.legend(frameon=True, loc="upper right", fontsize=24)
# plt.savefig(CSV_PATH / f"tmp{suff}.png")


# m, s = df["MAE"].agg(["mean", "sem"])
# ax[0].axhline(m, color="red", linestyle="--", label="DAVE MAE mean")
# ax.fill_between(
#     eform_bins,
#     m - 1.96 * s,
#     m + 1.96 * s,
#     alpha=0.3,
#     color="red",
#     label="DAVE MAE 95% CI",
# )
# ax[0].legend(frameon=True, bbox_to_anchor=(0.12, 0.915), loc="center left", fontsize=24)
# ax[0].set_ylabel("MAE +/- 1 std for each MACE bin", fontsize=24)
# ax[1].set_ylabel("std of MAE for each MACE bin", fontsize=24)
# ax[1].set_xlabel("Formation Energy", fontsize=24)
# ax[1].plot(eform_bins, eform_bin_mae_std, color="red")