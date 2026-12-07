"""Pure source-table rendering. This file can be copied with an independent figure."""
import argparse
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter
import yaml

COLORS={"Lymphoma":"#377EB8","Leukemia":"#41AB5D","RMS":"#E64B35",
        "Rhabdomyosarcoma":"#E64B35","Low":"#4575B4","Medium":"#E6A23C","High":"#D95F59",
        "BA":"#2D72B8","Macro-F1":"#8B59B5","Macro-AUROC":"#C35A1D",
        "accuracy":"#366BA1","macro_precision":"#208576","macro_recall":"#604987",
        "macro_F1":"#D7762C","macro_AUROC":"#C05A35",
        "baseline":"#AAAAAA","emsc":"#2878B5","matched_pool":"#E6A23C",
        "aug1":"#5072A7","aug2":"#41AB5D","aug3":"#8C6BB1","pool":"#A66332",
        "Pooling":"#E6A23C","Aug2":"#41AB5D","Recovered":"#41AB5D","Lost":"#E05F4A",
        "Measured":"#555555","Generated":"#41AB5D","Training":"#777777",
        "Held-out":"#CB3535","Held-out mean":"#169C80","fresh":"#2878B5","repeat256":"#E6A23C"}
DEFAULT=["#2878B5","#41AB5D","#E6A23C","#8C6BB1","#B35454"]
LABELS={1:"Lymphoma",2:"Leukemia",5:"RMS"}

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def pal(d,i,override):
    return override.get(d,COLORS.get(d,DEFAULT[i%len(DEFAULT)]))

def cap_keys(table):
    return table.drop_duplicates().tolist()

DISEASE_ORDER = ("Lymphoma", "Leukemia", "RMS")
DISEASE_MAPS = dict(Lymphoma="Reds", Leukemia="Greens", RMS="Blues")
SPECTRAL_WINDOWS = ((1000, 1700), (2820, 3000))


def spectral_axes(container):
    """Allocate two true wavenumber axes with a shared absorbance/loading scale."""
    fig = container.get_figure()
    slot = container.get_subplotspec()
    grid = slot.subgridspec(1, 2, width_ratios=(700, 180), wspace=.022)
    left = fig.add_subplot(grid[0])
    right = fig.add_subplot(grid[1], sharey=left)
    container.set_axis_off()
    for i, (axis, (low, high)) in enumerate(zip((left, right), SPECTRAL_WINDOWS)):
        axis.set_xlim(low, high)
        axis.set_xticks(np.arange(np.ceil(low / 100) * 100, high + 1, 100))
        axis.tick_params(length=3, width=1.1, pad=2, labelsize=8)
        axis.spines[["top", "right"]].set_visible(False)
        for name in ("left", "bottom"):
            axis.spines[name].set_linewidth(1.5)
        marker_x = 1 if i == 0 else 0
        axis.plot(marker_x, 0, marker=[(-1, -1), (1, 1)], markersize=7,
                  markeredgewidth=1.2, color="black", transform=axis.transAxes,
                  linestyle="none", clip_on=False)
    right.spines["left"].set_visible(False)
    right.tick_params(left=False, labelleft=False)
    left.set_xlabel(r"Wavenumber/cm$^{-1}$", labelpad=6, fontweight="bold")
    left.xaxis.label.set_x(.69)
    return left, right


def profiles(ax, d, p, c):
    axes = spectral_axes(ax)
    offset = 0.
    for disease in ("RMS", "Lymphoma", "Leukemia"):
        group = d[d.disease.eq(disease) & d.origin.eq(p.get("origin", "All represented"))]
        group = group.sort_values("wavenumber")
        if group.empty:
            continue
        center = group["mean"].to_numpy()
        spread = group.sd.to_numpy()
        color = matplotlib.colormaps[DISEASE_MAPS[disease]](.7)
        for axis in axes:
            axis.plot(group.wavenumber, center + offset, color=color, linewidth=1.55,
                      label=f"{disease} (n={int(group.n_spectra.iloc[0])})")
            axis.fill_between(group.wavenumber, center + offset - spread,
                              center + offset + spread, color=color, alpha=.25)
        offset += np.nanmax(center) * p.get("stack_scale", 1.05)
    axes[0].set_ylabel("Absorbance/a.u.", fontweight="bold")
    axes[0].legend(frameon=False, fontsize=p.get("legend_fontsize", 8.5),
                   loc="upper left", handlelength=1.6, borderaxespad=.35)


def scores(ax, d, p, c):
    x, y = p.get("x", "PC1"), p.get("y", "PC2")
    if p.get("selected_disease"):
        disease = p["selected_disease"]
        d = d[d.disease.eq(disease)]
        cmap = matplotlib.colormaps[DISEASE_MAPS[disease]]
        for origin, shade, marker, alpha, size in (
            ("Generated", .53, "o", .12, 6), ("Measured", .97, "*", .85, 14),
        ):
            group = d[d.origin.eq(origin)]
            ax.scatter(group[x], group[y], s=size, color=cmap(shade),
                       alpha=alpha, marker=marker, linewidths=0, rasterized=True,
                       label="Augmented" if origin == "Generated" else "Real")
    elif p.get("group") == "origin":
        for (disease, origin), group in d.groupby(["disease", "origin"], sort=False):
            cmap = matplotlib.colormaps[DISEASE_MAPS[disease]]
            style = {
                "Training": dict(s=8, color=cmap(.58), linewidths=0, alpha=.26),
                "Held-out": dict(s=14, facecolors="none", edgecolors=cmap(.98),
                                 linewidths=.45, alpha=.8),
                "Held-out mean": dict(s=35, marker="*", color="black", linewidths=0),
            }
            ax.scatter(group[x], group[y], rasterized=True, **style[origin])
    else:
        for disease in ("Leukemia", "Lymphoma", "RMS"):
            group = d[d.disease.eq(disease)]
            cmap = matplotlib.colormaps[DISEASE_MAPS[disease]]
            if "display_shade" in group:
                colors = cmap(group.display_shade.to_numpy())
            else:
                patients = sorted(group.id.unique())
                palette = dict(zip(patients, cmap(np.linspace(.20, .90, len(patients)))))
                colors = np.asarray([palette[patient] for patient in group.id])
            if len(group):
                ax.scatter(group[x], group[y], s=p.get("marker_size", 12), c=colors,
                           alpha=.45, linewidths=0, rasterized=True)
            if p.get("label_patients"):
                for pid, rows in group.groupby("id", sort=False):
                    ax.annotate(pid, (rows[x].median(), rows[y].median()), fontsize=5)
    ax.set_xlabel(p.get("xlabel", x),
                  fontweight="bold")
    ax.set_ylabel(p.get("ylabel", y),
                  fontweight="bold")
    for spine in ax.spines.values():
        spine.set_visible(True)
    ax.tick_params(width=1.2, length=3)
    if not p.get("label_patients"):
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))


def loadings(ax, d, p, c):
    axes = spectral_axes(ax)
    d = d.sort_values("wavenumber")
    offset = 0.
    colors = ("Purples", "Blues", "Greens", "Oranges")
    for i, key in enumerate(p.get("columns", ["PC1", "PC2", "PC3", "PC4"])):
        ev = d.get("EV" + key[-1])
        label = key + (f" ({ev.iloc[0]:.1%})" if ev is not None else "")
        centered = d[key] - d[key].mean()
        for axis in axes:
            axis.axhline(offset, ls="--", color="gray", linewidth=.65, alpha=.45)
            axis.plot(d.wavenumber, centered + offset, label=label,
                      color=matplotlib.colormaps[colors[i]](.75), linewidth=1.35)
        offset += centered.abs().max() * 1.5
    axes[0].set_ylabel("Loading/a.u.", fontweight="bold")
    axes[0].legend(frameon=False, loc="upper left", fontsize=8.5, borderaxespad=.35)


def bars(ax,d,p,c):
    x,cat=p.get("x","method"),p.get("group")
    value=p.get("value","estimate")
    order=p.get("order",cap_keys(d[x]))
    cats=p.get("group_order", cap_keys(d[cat])) if cat else [None]
    width=min(.65,.74/max(1,len(cats)))
    base=np.arange(len(order))
    for n,k in enumerate(cats):
        q=d[d[cat].eq(k)] if cat else d
        atx=base+width*(n-(len(cats)-1)/2)
        hs=q.groupby(x)[value].mean().reindex(order)
        first=q.drop_duplicates(x).set_index(x).reindex(order)
        err=first[p["err"]].fillna(0).to_numpy() if "err" in p else None
        if "low" in p:
            err=np.vstack([(hs-first[p["low"]]).clip(lower=0).fillna(0),(first[p["high"]]-hs).clip(lower=0).fillna(0)])
        co=pal(k,n,c) if cat else [pal(m,j,c) for j,m in enumerate(order)]
        if p.get("dots"):
            for j,m in enumerate(order):
                v=q[q[x].eq(m)][value].to_numpy()
                if p.get("show_seeds", True):
                    ax.scatter(np.linspace(-width*.27,width*.27,len(v))+atx[j],v,
                               s=13,color=pal(k,n,c),alpha=.30,zorder=3)
            if "err" not in p:err=q.groupby(x)[value].std().reindex(order).fillna(0).to_numpy()
            ax.errorbar(atx, hs, yerr=err, fmt=p.get("markers", ["o","s","^"])[n % 3], ms=4.5,
                        color=pal(k,n,c), capsize=3, label=k, markeredgecolor=p.get("marker_edge", pal(k,n,c)), zorder=4)
            if "seed" in q and p.get("mark_seed42",True):
                points=q[q.seed.eq(42)].drop_duplicates(x).set_index(x).reindex(order)
                ax.scatter(atx,points[value],facecolors="none",edgecolors="#B93633",s=38,lw=.65,zorder=5)
        else:
            ax.bar(atx,hs,yerr=err,width=width,color=co,edgecolor="#303030",lw=.45,
                   error_kw={"elinewidth":.72,"capsize":2.5},label=p.get("group_labels", {}).get(k,k),zorder=2)
        if p.get("annotate"):
            upper = err[-1] if hasattr(err,"ndim") and err.ndim==2 else err
            if upper is None:upper = np.zeros(len(hs))
            for xx,yy,ee in zip(atx,hs,upper):
                if pd.notna(yy):
                    ax.annotate(f"{yy:.{p.get('decimals',3)}f}",(xx,yy+ee),textcoords="offset points",xytext=(0,4),ha="center",fontsize=p.get("annotation_size",7.5),weight="bold",color="black")
    labels=[]
    for m in order:
        label=p.get("labels",{}).get(str(m),str(m))
        if p.get("delta_label"):
            rows = d[d[x].eq(m)]
            delta = rows[p["delta_label"]].iloc[0]
            height = (rows[value] + (rows[p["err"]].fillna(0) if "err" in p else 0)).max()
            ax.annotate(f"Δ {delta:+.{p.get('delta_decimals', 3)}f}", (len(labels), height),
                        xytext=(0, 19), textcoords="offset points", ha="center",
                        fontsize=8, fontweight="bold")
        labels.append(label)
    ax.set_xticks(base,labels,
                  rotation=p.get("rotation",0),ha="right" if p.get("rotation") else "center")
    ax.set_ylabel(p.get("ylabel",value), fontweight="bold")
    ax.set_xlabel(p.get("xlabel", ""), fontweight="bold")
    if p.get("reference") is not None: ax.axhline(p["reference"],color="0.38",lw=.75,ls="--",zorder=1)
    if cat and p.get("show_legend", True):
        ax.legend(frameon=False, fontsize=8, loc=p.get("legend", "best"),
                  bbox_to_anchor=p.get("legend_anchor"), ncols=p.get("legend_columns", 1))

def lines(ax,d,p,c):
    x=p.get("x","value");v=p.get("value","BA")
    for i,(k,g) in enumerate(d.groupby(p.get("group","metric"),sort=False)):
        mm=g.groupby(x)[v].agg(["mean","std"]).sort_index()
        label=str(k).replace("macro_AUROC","Macro-AUROC")
        if p.get("metric_styles"):
            color="#2878B5" if label.startswith("BA") else "#E6A23C"
            style="--" if "duplic" in label.lower() else "-"
        else:
            color=pal(k,i,c)
            style="-"
        ax.errorbar(mm.index,mm["mean"],yerr=mm["std"].fillna(0),marker=("o","s","^")[i%3],ms=4,capsize=3,label=label,color=color,ls=style)
        if p.get("star") in mm.index:
            ax.scatter(p["star"],mm.loc[p["star"],"mean"],marker="*",s=100,color=color,edgecolor="white",linewidth=.4,zorder=5)
    if p.get("log"):ax.set_xscale("log",base=2)
    if p.get("mark"):
        ax.axvline(p["mark"],color="0.4",lw=.75,ls="--")
    if p.get("ticks") is not None:
        ax.set_xticks(p["ticks"], p.get("tick_labels", p["ticks"]))
    ax.set(xlabel=p.get("xlabel",x),ylabel=p.get("ylabel",v))
    if p.get("legend",True):ax.legend(frameon=False,fontsize=8)

def matrix(ax,d,p,c):
    x,y,val=p.get("x","pred_group"),p.get("y","true_group"),p.get("value","count")
    xs=p.get("xorder",cap_keys(d[x]));ys=p.get("yorder",cap_keys(d[y]))
    mat=d.pivot(index=y,columns=x,values=val).reindex(index=ys,columns=xs)
    z=mat.to_numpy(float, copy=True)
    if p.get("normalize"):
        rows=np.nansum(z,axis=1,keepdims=True)
        z=np.divide(z,rows,out=np.full_like(z,np.nan),where=rows>0)
    else:rows=None
    vmax=1.0 if p.get("normalize") or val=="BA" else p.get("vmax",12)
    cmap=p.get("cmap","Blues")
    vmax = p.get("vmax", vmax)
    vmin = p.get("vmin", 0)
    img = ax.imshow(z, cmap=cmap, vmin=vmin, vmax=vmax,
                    aspect=p.get("aspect", "equal" if val=="count" else "auto"))
    for spine in ax.spines.values():
        spine.set_visible(True)
    mapping=p.get("labels",{})
    ax.set_xticks(range(len(xs)),[mapping.get(x,LABELS.get(x,x)) for x in xs],rotation=p.get("rotation",22),ha="right")
    ax.set_yticks(range(len(ys)),[mapping.get(y,LABELS.get(y,y)) for y in ys])
    for i,j in np.ndindex(z.shape):
        if np.isfinite(z[i,j]):
            text=f"{z[i,j]:.2f}" if p.get("normalize") or val=="BA" else f"{int(z[i,j])}"
            ax.text(j,i,text,ha="center",va="center",fontsize=p.get("annotation_size", 9),weight="bold",color="white" if z[i,j] > p.get("white_threshold", vmin + .56*(vmax-vmin)) else "#202020")
    ax.set(xlabel=p.get("xlabel","Predicted diagnosis"),ylabel=p.get("ylabel","True diagnosis"))
    if p.get("bold_labels"):
        for label in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
            label.set_fontweight("bold")
        ax.xaxis.label.set_fontweight("bold")
        ax.yaxis.label.set_fontweight("bold")
    if p.get("hide_xticks"):
        ax.tick_params(bottom=False, labelbottom=False)
    if p.get("hide_yticks"):
        ax.tick_params(left=False, labelleft=False)
    if p.get("colorbar"):
        ax.get_figure().colorbar(img,ax=ax,fraction=.055,pad=.02)

def box(ax,d,p,c):
    cat=p.get("x","disease")
    cat_values=p.get("order", cap_keys(d[cat]))
    value=p.get("value","value")
    grp=p.get("group","origin")
    kinds=p.get("group_order",cap_keys(d[grp])) if grp else [None]
    bw=min(.36,.75/len(kinds))
    for i,key in enumerate(kinds):
        qa=d[d[grp].eq(key)] if grp else d
        vals=[qa.loc[qa[cat].eq(g),value].dropna() for g in cat_values]
        artists = ax.boxplot(vals,positions=np.arange(len(vals))+bw*(i-(len(kinds)-1)/2),widths=bw*.9,
                   patch_artist=True,showfliers=p.get("showfliers",False),
                   boxprops=dict(facecolor=pal(key,i,c),linewidth=.8,alpha=.65),medianprops=dict(color="#222"))
        if p.get("disease_colors"):
            for patch, disease in zip(artists["boxes"], cat_values):
                patch.set_facecolor(c[disease])
    if p.get("box_frame"):
        for spine in ax.spines.values():
            spine.set_visible(True)
    if p.get("zero_line"):
        ax.axhline(0, color="0.5", linewidth=.65, linestyle="--", zorder=0)
    ax.set_xticks(range(len(cat_values)),[p.get("labels", {}).get(v,v) for v in cat_values],rotation=p.get("rotation",0),ha="right" if p.get("rotation",0) else "center")
    if grp and p.get("show_legend", True):
        ax.legend(handles=[Line2D([],[],color=pal(k,i,c),marker="s",ls="None",label=k) for i,k in enumerate(kinds)],frameon=False,fontsize=7)
    ax.set_ylabel(p.get("ylabel",value), fontweight="bold")
    ax.set_xlabel(p.get("xlabel", ""), fontweight="bold")

def hetero(ax,d,p,c):
    order=["Lymphoma","Leukemia","RMS"]
    for i,(disease,g) in enumerate(d.groupby("disease",sort=False)):
        center=order.index(disease)
        for j,(label,rows) in enumerate(g.groupby("Heterogeneity group",sort=False)):
            offsets=np.linspace(-.11,.11,len(rows))
            ax.scatter(center+offsets,rows["Normalized mean distance"],s=23,color=pal(label,j,c),
                       edgecolor="0.28",linewidth=.4,label=label if i==0 else None)
    ax.axhline(1,ls="--",c="#777777",lw=.75)
    ax.set_xticks(range(3),order)
    ax.set_ylabel("Normalized inter-patient distance", fontweight="bold")
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    key = ("Low","Medium","High")
    ax.legend([by_label[label] for label in key], key, frameon=False,fontsize=8,
              ncols=3 if p.get("horizontal_legend") else 1,
              loc="upper center" if p.get("horizontal_legend") else "upper right",
              bbox_to_anchor=(.5,1.15) if p.get("horizontal_legend") else None)

def simplex(ax, d, p, c):
    vertex = np.array([[0.,0.],[1.,0.],[.5,np.sqrt(3)/2]])
    perimeter = np.vstack([vertex, vertex[0]])
    ax.plot(*perimeter.T,color="black",lw=1.15)
    for i in range(3):
        a, b, opposite = np.roll(vertex, i, axis=0)
        for t in (.25,.50,.75):
            endpoints = (1-t)*np.vstack([a,b]) + t*opposite
            ax.plot(*endpoints.T,color=".72",linestyle=":",linewidth=.65)
    points = d[["prob_1","prob_2","prob_5"]].to_numpy() @ vertex
    correct = d.pred_group.to_numpy()==d.true_group.to_numpy()
    for i,(cl, label) in enumerate(LABELS.items()):
        group = d.true_group.to_numpy()==cl
        color = c[label]
        for mask, mark in ((correct,"o"),(~correct,"X")):
            ax.scatter(*points[group & mask].T,s=34,marker=mark,color=color,
                       edgecolor="black",linewidth=.45)
        ax.annotate(label,vertex[i],xytext=(-5,-11) if i==0 else (5,-11) if i==1 else (0,8),
                    textcoords="offset points",ha="center",fontweight="bold",color=color,fontsize=8.5)
    ax.set_aspect("equal")
    ax.set(xlim=(-.10,1.10),ylim=(-.09,.98))
    ax.axis("off")


def scheme(ax,d,p,c):
    ax.axis("off")
    for r in d.itertuples(index=False):
        ax.text(r.x,r.y,r.label,color="#13282D",ha="center",va="center",fontsize=p.get("box_font",9),
            bbox={"boxstyle":"round,pad=.58","facecolor":r.fill,"edgecolor":"#33505E","lw":.9},transform=ax.transAxes)
        if r.x_from is not None and pd.notna(r.x_from):
            ax.annotate("",xy=(r.x,r.y+.055),xytext=(r.x_from,r.y_from-.055),xycoords=ax.transAxes,
                        arrowprops=dict(arrowstyle="->",color="#496274",shrinkA=4,shrinkB=4,lw=1))

def interval(ax,d,p,c):
    ticks=[]
    for i,(label,values) in enumerate(d.groupby("label",sort=False)):
        r=values.iloc[0]
        if "delta_BA" in values:
            points=values.sort_values("seed")
            jitter=np.linspace(-.12,.12,len(points))
            ax.scatter(points.delta_BA,np.full(len(points),i)+jitter,s=16,color="#41AB5D",alpha=.42,zorder=2)
        ax.errorbar(r.estimate,i,xerr=[[max(0,r.estimate-r.low)],[max(0,r.high-r.estimate)]],fmt="D",capsize=3,c="#1b3b2c",zorder=4)
        ticks.append(label)
    ax.axvline(0,ls="--",c=".5",lw=.8)
    ax.set_yticks(range(len(ticks)),ticks)
    ax.set_xlabel(p.get("xlabel","Paired ΔBA"))

def peak_positions(ax, d, p, c):
    for spine in ax.spines.values():
        spine.set_visible(True)
    for i, disease in enumerate(DISEASE_ORDER):
        values = d[d.Disease.eq(disease)].set_index("feature").reindex(p["order"])
        ax.scatter(np.arange(len(values)) + (i - 1)*.16, values["Median difference"],
                   s=22, color=c[disease], edgecolor="black", linewidth=.4, zorder=3)
    ax.axhline(0, color="0.45", linestyle="--", linewidth=.85)
    ax.set_xticks(range(len(p["order"])), p["order"], rotation=28, ha="right")
    ax.set_ylabel(p["ylabel"])


def category_stack(ax, d, p, c):
    order = p["order"]
    x = np.arange(len(order))
    bottom = np.zeros(len(order))
    for status in p["group_order"]:
        y = (d[d.category.eq(status)].set_index("disease")["count"]
             .reindex(order, fill_value=0).to_numpy())
        color = c.get(status, "#AAAAAA")
        ax.bar(x, y, bottom=bottom, color=color, label=status, edgecolor="black",
               linewidth=.8, width=.65)
        for j in np.flatnonzero(y):
            ax.text(j, bottom[j]+y[j]/2, str(y[j]), ha="center", va="center",
                    color="white" if status == "Both correct" else "black",
                    fontsize=9, fontweight="bold")
        bottom += y
    ax.set_xticks(x, order)
    ax.set_ylabel(p.get("ylabel", "Number of patients"))
    ax.legend(frameon=False, fontsize=8, ncols=2,
              loc=p.get("legend_location", "lower center"),
              bbox_to_anchor=p.get("legend_anchor", (.5, 1.015)))


def sensitivity_points(ax, d, p, c):
    order = p["order"]
    x = np.arange(len(order))
    for i, (method, label) in enumerate((("baseline", "Baseline"), ("aug2", "Augmentation 2"))):
        rows = d[d.method.eq(method)].set_index("disease").reindex(order)
        y = rows.sensitivity
        ax.errorbar(x + (i-.5)*.25, y, yerr=[y-rows.lo_95, rows.hi_95-y],
                    fmt="o", capsize=3, color=c[method], markeredgecolor="black",
                    markeredgewidth=.65, label=label)
    ax.set_xticks(x, order)
    ax.set_ylabel("Sensitivity")
    ax.legend(frameon=False, fontsize=8, ncols=2,
              loc=p.get("legend_location", "lower center"),
              bbox_to_anchor=p.get("legend_anchor", (.5, 1.015)))


PLOTTERS={"profiles":profiles,"scores":scores,"loadings":loadings,"bars":bars,"lines":lines,
          "matrix":matrix,"box":box,"peak_positions":peak_positions,"category_stack":category_stack,"sensitivity_points":sensitivity_points,"heterogeneity":hetero,"simplex":simplex,"scheme":scheme,"interval":interval}

def figure_legend(kind, panels, colors):
    """Build one legend for repeated visual encodings across manuscript panels."""
    if kind == "representation":
        disease = panels[0]["selected_disease"]
        cmap = matplotlib.colormaps[DISEASE_MAPS[disease]]
        return [Line2D([], [], marker=marker, color=color, ls="none", label=label)
                for marker, color, label in (("o", cmap(.68), disease), ("o", cmap(.35), "Augmented"),
                                             ("*", cmap(.97), "Real"))]
    if kind == "spectral_quality":
        patches = [Patch(color=colors["Measured"], label="Real")]
        patches += [Patch(color=color, label=f"Augmentation {i} synthetic")
                    for i, color in enumerate(("#4a8fbc","#5ca777","#e1a64a"),1)]
        return patches + [Line2D([], [], marker="o", color=colors[d], ls="none", label=d)
                          for d in DISEASE_ORDER]
    if kind == "simplex":
        return [Line2D([], [], marker=marker, color=color, markeredgecolor="black",
                       markersize=6, ls="none", label=label)
                for marker,color,label in [*(("o",colors[d],d) for d in DISEASE_ORDER),
                    ("o",".55","Correct classification"),("X",".55","Incorrect classification")]]
    if kind in ("seed_metrics", "ablation"):
        labels = [("BA","D"),("Macro-F1","D"),("Macro-AUROC","D")]
        if kind == "ablation":
            labels = [("BA","o"),("Macro-AUROC","D")]
        handles = [Line2D([], [], marker=m, color=colors[label], label=label, lw=1)
                   for label, m in labels]
        if kind == "seed_metrics":
            handles.append(Line2D([], [], marker="o", mec="#b93633", mfc="none", ls="none", label="Seed 42"))
        else:
            handles.extend(Line2D([], [], ls=ls, color="0.3", label=label)
                           for ls, label in (("-", "Fresh generation (C only)"), ("--", "Duplicated 256 (C only)")))
        return handles
    return []


def figure_axes(cfg):
    fig = plt.figure(figsize=cfg["figsize"], layout="constrained")
    layout = fig.get_layout_engine()
    layout.set(w_pad=.035, h_pad=.025, wspace=.075, hspace=.065)
    ncol, nrow = cfg["cols"], cfg["rows"]
    mode = cfg.get("layout")
    span = cfg.get("bottom_columns", ncol)
    cell_count = 6 if mode == "figure6" else span
    top_legend = cfg.get("shared_legend") in {"seed_metrics", "ablation"}
    bottom_legend = cfg.get("shared_legend") in {"representation", "spectral_quality", "simplex"}
    headers = cfg.get("row_headers", [""] * nrow)
    rows = []
    if top_legend:
        rows.append(("legend", .12))
    for i in range(nrow):
        if headers[i]:
            rows.append((headers[i], .13))
        ratio = .70 if mode == "spanning" and i == 0 else 1.
        rows.append((i, ratio))
    if bottom_legend:
        rows.append(("legend", .14))
    extra = int(bool(cfg.get("shared_colorbar")))
    row_labels = cfg.get("row_labels")
    grid = fig.add_gridspec(len(rows), cell_count + extra + int(bool(row_labels)),
                           height_ratios=[r for _, r in rows],
                           width_ratios=([.13] if row_labels else []) + [1]*cell_count
                           + ([.055] if extra else []))
    axes, legend = [], None
    for i, (name, _) in enumerate(rows):
        if not isinstance(name, int):
            band = fig.add_subplot(grid[i, :cell_count])
            band.set_axis_off()
            if name == "legend":
                legend = band
            else:
                band.text(.5,.5,name,ha="center",va="center",fontweight="bold",
                          fontsize=cfg["style"]["title_size"])
            continue
        first = int(bool(row_labels))
        if row_labels:
            side = fig.add_subplot(grid[i,0])
            side.set_axis_off()
            side.text(.5,.5,row_labels[name],ha="center",va="center",rotation=90,
                      color="#a5161b",fontweight="bold",fontsize=12)
        if mode == "spanning" and name == 0:
            axes.append(fig.add_subplot(grid[i, :cell_count]))
        elif mode == "figure6":
            step = 3 if name == 0 else 2
            axes.extend(fig.add_subplot(grid[i, c:c+step]) for c in range(0,6,step))
        else:
            axes.extend(fig.add_subplot(grid[i, first+c]) for c in range(cell_count))
    return fig, axes, legend, (fig.add_subplot(grid[:, -1]) if extra else None)


def render(folder,selected=None):
    root=Path(folder)
    cfg=yaml.safe_load((root/"figure_config.yaml").read_text())
    style=cfg["style"]
    opt={"font.family":[style.get("font_family","Arial"),"DejaVu Sans"],"font.size":style.get("font_size",9),"axes.linewidth":style.get("axis_linewidth",.85),
         "lines.linewidth":style.get("line_width",1.15),"pdf.fonttype":42,"svg.fonttype":"none",
         "axes.spines.top":False,"axes.spines.right":False,"figure.facecolor":"white","axes.facecolor":"white"}
    outputs=[]
    stamp={"figure":cfg["figure_id"],"created_utc":datetime.now(timezone.utc).isoformat(),
       "source_experiment":cfg["source_experiment"],"notebook":cfg["notebook"],"validation_protocol":cfg["protocol"],
       "seeds":cfg["seeds"],"n_patients":cfg["n_patients"],"source_tables":{},"config_sha256":digest(root/"figure_config.yaml"),
       "renderer_sha256":digest(Path(__file__)),"script_sha256":digest(root/"plot_figure.py"),"panels":{}}
    with plt.rc_context(opt):
        panels=cfg["panels"]
        if selected is not None:panels=[p for p in panels if p["id"] in selected]
        fig, axes, legend_ax, color_ax = figure_axes(cfg)
        for ax in axes:
            ax.set_visible(False)
        for i,p in enumerate(panels):
            read=root/p["file"]
            d=pd.read_csv(read,float_precision="round_trip")
            if d.empty:raise ValueError(f"{read} has no data")
            stamp["source_tables"][p["file"]]=digest(read)
            stamp["panels"][p["id"]]={"source":p["file"],"source_result":p.get("source"),"source_result_sha256":p.get("source_sha256"),"rows":len(d),"n_spectra":p.get("n_spectra","See source"),"definition":p.get("definition",p["kind"])}
            def paint(ax):
                ax.set_visible(True)
                f=PLOTTERS[p["kind"]]
                colors=style.get("colors", {}) | p.get("colors", {})
                f(ax,d,p,colors)
                plot_axis = ax
                if p["kind"] in ("profiles", "loadings"):
                    plot_axis = ax.get_figure().axes[-2]
                if p.get("ylim"):
                    plot_axis.set_ylim(*p["ylim"])
                if p.get("xlim"):
                    plot_axis.set_xlim(*p["xlim"])
                ax.set_title(p.get("title",""),fontsize=style.get("title_size",10),weight="bold",
                             pad=p.get("title_pad", 6))
                if p.get("frame"):
                    for spine in plot_axis.spines.values():
                        spine.set_visible(True)
                if p.get("show_panel_id", True):
                    plot_axis.text(-.14, 1.015, p["id"], transform=plot_axis.transAxes,
                                   fontsize=style.get("panel_size", 12), ha="left", va="bottom",
                                   fontweight="bold")
            paint(axes[i])
            formats = style.get("panel_formats", [])
            if formats:
                ph,ap=plt.subplots(figsize=tuple(cfg.get("panel_size",[5.0,3.75])),layout="constrained")
                paint(ap)
                for ftype in formats:
                    fp=root/"panels"/f"{p['id']}.{ftype}"
                    fp.parent.mkdir(exist_ok=True)
                    ph.savefig(fp,dpi=style["dpi"],facecolor="white",bbox_inches="tight")
                    outputs.append(fp)
                plt.close(ph)
        if legend_ax is not None:
            handles = figure_legend(cfg["shared_legend"], panels, style.get("colors", {}))
            legend_ax.legend(handles=handles, loc="center", ncols=len(handles), frameon=False)
        if color_ax is not None:
            if cfg["figure_id"] == "Figure_05":
                color_ax.set_box_aspect(21)
            else:
                color_ax.set_box_aspect(32)
            fig.colorbar(axes[0].images[0], cax=color_ax, label=cfg["shared_colorbar"],
                         ticks=cfg.get("colorbar_ticks"))
        for ext in style.get("formats",["png","pdf","svg"]):
            dest=root/f"{cfg['figure_id']}.{ext}"
            fig.savefig(dest,dpi=style["dpi"],facecolor="white",bbox_inches="tight")
            outputs.append(dest)
        plt.close(fig)
    stamp["output_hashes"]={str(p.relative_to(root)):digest(p) for p in outputs}
    stamp["reproduction_status"]="REGENERATED_FROM_REPLAYED_SOURCE_TABLES"
    stamp["statistical_definitions"]=cfg.get("statistical_definitions","See caption and per-panel definitions")
    (root/"manifest.json").write_text(json.dumps(stamp,indent=2,ensure_ascii=False)+"\n")
    return stamp

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--panels",nargs="+")
    a=parser.parse_args()
    render(a.folder,a.panels)
