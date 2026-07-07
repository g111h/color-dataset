# -*- coding: utf-8 -*-
"""Formula-ratio analysis for composite plant pigments C11-C12."""

from __future__ import annotations

import re
from pathlib import Path

import colour
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paper_figure_layout import (
    apply_axis_typography, apply_fixed_y_label_position, apply_legend_typography,
    apply_square_panel_box, make_full_width_three_panel_figure, save_svg_png,
    thin_overlapping_ticks, validate_panel_geometry,
)

ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/"data"; ANALYSIS=ROOT/"data_analysis"; IMAGES=ROOT/"data_image"
LAB_FILE=DATA/"Lab训练总表.csv"; RULE_FILE=DATA/"编号规则.csv"
STATS_FILE=ANALYSIS/"复合植物配方梯度_统计指标.csv"
MOVE_STEM=IMAGES/"复合植物配方梯度_轴向与色相变化"
MIX_STEM=IMAGES/"复合植物配方梯度_彩度与线性混色偏离"
SPECTRA_STEM=IMAGES/"复合植物配方梯度_反射率与综合色度轨迹"
WAVELENGTHS=np.arange(380,781); GROUPS=["C11","C12"]
NAMES={"C11":"Wisteria Purple","C12":"Sap Green"}
COMPONENTS={"C11":"Eosin fraction (%)","C12":"Gamboge fraction (%)"}
COLORS={"C11":"#9662A2","C12":"#79A85B"}; PATTERN=re.compile(r"^(C(?:11|12))-([1-4])$")
GRADIENT_COLORS=["#C6D4E8","#8FAACB","#5D77A4","#293C66"]


def read_csv(path):
    for enc in ("utf-8-sig","utf-8","gb18030","gbk"):
        try:return pd.read_csv(path,encoding=enc)
        except UnicodeDecodeError:pass
    raise RuntimeError(f"Unable to read {path}")


def parse_first_percent(value: object) -> float:
    numbers=re.findall(r"(\d+(?:\.\d+)?)%",str(value)); return float(numbers[0]) if numbers else np.nan


def load_data()->tuple[pd.DataFrame,np.ndarray]:
    lab=read_csv(LAB_FILE); rules=read_csv(RULE_FILE)
    df=lab[lab["Label"].astype(str).str.match(PATTERN)].copy()
    df[["Group","Gradient"]]=df["Label"].str.extract(PATTERN); df["Gradient"]=df["Gradient"].astype(int)
    formula_col=next(c for c in rules.columns if "配方" in c)
    df=df.merge(rules[["编号",formula_col]],left_on="Label",right_on="编号",how="left")
    df["First_component_pct"]=df[formula_col].map(parse_first_percent); df["Pigment"]=df["Group"].map(NAMES)
    df["Chroma"]=np.hypot(df["a"],df["b"]); df["Hue_deg"]=np.mod(np.degrees(np.arctan2(df["b"],df["a"])),360)
    df=df.sort_values(["Group","Gradient"]).reset_index(drop=True)
    raw={str(r["Label"]):r for _,r in lab[lab["Label"].astype(str).str.match(PATTERN)].iterrows()}
    spectra=[]
    for label in df["Label"]:
        r=raw[label]; refl=np.array([r[f"{w}nm_reflectance"] for w in WAVELENGTHS],float)
        base=np.array([r[f"{w}nm_baseline"] for w in WAVELENGTHS],float)
        spectra.append(np.divide(refl,base,out=np.full_like(refl,np.nan),where=base!=0)*100)
    spectra=np.asarray(spectra); df["Mean_reflectance"]=np.nanmean(spectra,axis=1)
    df["Hue_unwrapped_deg"]=np.nan
    df["Linear_Lab_DE00"]=0.0; df["Linear_spectral_RMSE"]=0.0; df["Linear_chroma_difference"]=0.0
    for group in GROUPS:
        idx=df.index[df["Group"]==group].tolist(); ratios=df.loc[idx,"First_component_pct"].to_numpy(float)
        hues=np.degrees(np.unwrap(np.radians(df.loc[idx,"Hue_deg"].to_numpy(float))))
        df.loc[idx,"Hue_unwrapped_deg"]=hues
        lab1=df.loc[idx[0],["L","a","b"]].to_numpy(float); lab4=df.loc[idx[-1],["L","a","b"]].to_numpy(float)
        s1,s4=spectra[idx[0]],spectra[idx[-1]]
        for i,ratio in zip(idx,ratios):
            t=(ratio-ratios[0])/(ratios[-1]-ratios[0]); predicted_lab=(1-t)*lab1+t*lab4; predicted_s=(1-t)*s1+t*s4
            actual_lab=df.loc[i,["L","a","b"]].to_numpy(float)
            df.loc[i,"Linear_Lab_DE00"]=float(colour.delta_E(predicted_lab,actual_lab,method="CIE 2000"))
            df.loc[i,"Linear_spectral_RMSE"]=float(np.sqrt(np.mean((spectra[i]-predicted_s)**2)))
            predicted_c=float(np.hypot(predicted_lab[1],predicted_lab[2]))
            df.loc[i,"Linear_chroma_difference"]=float(df.loc[i,"Chroma"]-predicted_c)
    if len(df)!=8:raise ValueError(f"Expected 8 samples, found {len(df)}")
    return df,spectra


def finish(fig,axes):
    for ax in axes:
        apply_axis_typography(ax);apply_fixed_y_label_position(ax);thin_overlapping_ticks(fig,ax)
        apply_square_panel_box(ax);apply_legend_typography(ax)
    validate_panel_geometry(fig,[(ax,None) for ax in axes])


def plot_axis_hue(df):
    fig,axes=make_full_width_three_panel_figure()
    specs=[("a","a*","(a) Red–Green Axis Movement"),("b","b*","(b) Yellow–Blue Axis Movement"),
           ("Hue_unwrapped_deg","Unwrapped hue angle (°)","(c) Hue Rotation Continuity")]
    for ax,(col,ylabel,title) in zip(axes,specs):
        for group in GROUPS:
            p=df[df["Group"]==group];ax.plot(p["First_component_pct"],p[col],color=COLORS[group],marker="o",linewidth=2,label=f"{group} {NAMES[group]}")
        ax.set_xticks([20,40,60,80]);ax.set_xlabel("First component fraction (%)");ax.set_ylabel(ylabel);ax.set_title(title);ax.grid(True,linestyle=":",alpha=.35)
    axes[0].legend(loc="best",framealpha=.88);finish(fig,axes);save_svg_png(fig,MOVE_STEM.with_suffix(".svg"),MOVE_STEM.with_suffix(".png"));plt.close(fig)


def plot_mixing_deviation(df):
    fig,axes=make_full_width_three_panel_figure()
    specs=[("Chroma","Chroma C*","(a) Chroma versus Formula Ratio"),
           ("Linear_Lab_DE00","ΔE00 from endpoint chord","(b) Departure from Linear Lab Mixing"),
           ("Linear_spectral_RMSE","Spectral RMSE (%)","(c) Departure from Linear Spectral Mixing")]
    for ax,(col,ylabel,title) in zip(axes,specs):
        for group in GROUPS:
            p=df[df["Group"]==group];ax.plot(p["First_component_pct"],p[col],color=COLORS[group],marker="o",linewidth=2,label=f"{group} {NAMES[group]}")
        ax.set_xticks([20,40,60,80]);ax.set_xlabel("First component fraction (%)");ax.set_ylabel(ylabel);ax.set_title(title);ax.grid(True,linestyle=":",alpha=.35)
    axes[0].legend(loc="best",framealpha=.88);finish(fig,axes);save_svg_png(fig,MIX_STEM.with_suffix(".svg"),MIX_STEM.with_suffix(".png"));plt.close(fig)


def plot_spectra_trajectory(df,spectra):
    fig,axes=make_full_width_three_panel_figure(); ax11,ax12,axab=axes
    for ax,group in zip((ax11,ax12),GROUPS):
        p=df[df["Group"]==group]
        for (_,r),s,c in zip(p.iterrows(),spectra[p.index],GRADIENT_COLORS):ax.plot(WAVELENGTHS,s,color=c,linewidth=2,label=f"{r['First_component_pct']:.0f}%")
        ax.set_xlim(380,780);ax.set_ylim(bottom=0);ax.set_xlabel("Wavelength (nm)");ax.set_ylabel("Reflectance (%)");ax.set_title(f"{group} {NAMES[group]}");ax.grid(True,linestyle=":",alpha=.3);ax.legend(loc="best",framealpha=.88)
    for group in GROUPS:
        p=df[df["Group"]==group];axab.plot(p["a"],p["b"],color=COLORS[group],marker="o",linewidth=2,label=f"{group} measured")
        axab.plot([p.iloc[0]["a"],p.iloc[-1]["a"]],[p.iloc[0]["b"],p.iloc[-1]["b"]],color=COLORS[group],linestyle="--",linewidth=1.2,label=f"{group} endpoint chord")
        for _,r in p.iterrows():axab.annotate(f"{r['First_component_pct']:.0f}%",(r["a"],r["b"]),xytext=(3,3),textcoords="offset points",fontsize=8)
    axab.set_xlabel("a*");axab.set_ylabel("b*");axab.set_title("Measured versus Linear a*b* Path");axab.grid(True,linestyle=":",alpha=.35);axab.legend(loc="best",framealpha=.88)
    finish(fig,axes);save_svg_png(fig,SPECTRA_STEM.with_suffix(".svg"),SPECTRA_STEM.with_suffix(".png"));plt.close(fig)


def main():
    ANALYSIS.mkdir(exist_ok=True);IMAGES.mkdir(exist_ok=True);df,spectra=load_data()
    cols=["Label","Group","Pigment","Gradient","First_component_pct","L","a","b","Chroma","Hue_deg","Hue_unwrapped_deg","Mean_reflectance","Linear_Lab_DE00","Linear_spectral_RMSE","Linear_chroma_difference"]
    df[cols].to_csv(STATS_FILE,index=False,encoding="utf-8-sig")
    plot_axis_hue(df);plot_mixing_deviation(df);plot_spectra_trajectory(df,spectra)
    print(f"Saved {len(df)} samples: {STATS_FILE}")


if __name__=="__main__":main()
