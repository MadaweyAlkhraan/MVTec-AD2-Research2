import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image
R="/home/claude/proj/MVTec-AD2-Research-main/"
plt.rcParams.update({"font.family":"Liberation Serif","font.size":8,"axes.linewidth":0.6,"axes.titlesize":8,"legend.fontsize":6.5})
cats=["fruit_jelly","vial","wallplugs"]; lab=["Fruit jelly","Vial","Wallplugs"]
abl=pd.read_csv(R+"results/additional_experiments/scoring_ablation.csv")
base=pd.read_csv(R+"results/additional_experiments/baseline_comparison.csv")
ci=pd.read_csv(R+"results/additional_experiments/bootstrap_confidence_intervals.csv").set_index("Category")
def a(var,rule): return [abl[(abl.Category==c)&(abl.Variant==var)&(abl.ScoringRule==rule)].AUROC.iloc[0] for c in cats]
mean=[base[(base.Category==c)&base.Method.str.startswith("Mean")].AUROC.iloc[0] for c in cats]
pca=[base[(base.Category==c)&base.Method.str.startswith("PCA")].AUROC.iloc[0] for c in cats]
# Fig2
fig,ax=plt.subplots(figsize=(3.4,2.2),dpi=300)
series=[("Mean image",mean,"#9e9e9e"),("PCA-16",pca,"#4c78a8"),("CNN-AE (MSE)",a("baseline","mse"),"#f58518"),("CNN-AE (Top-1%)",a("baseline","top1"),"#e45756"),("CNN-AE+Aug (MSE)",a("standard_aug","mse"),"#72b7b2")]
w=0.16; x=np.arange(3)
for i,(n,v,c) in enumerate(series):
    yerr=None
    if n=="CNN-AE (MSE)":
        lo=[v[j]-ci.loc[cats[j],"CI95_Low"] for j in range(3)]; hi=[ci.loc[cats[j],"CI95_High"]-v[j] for j in range(3)]
        yerr=[lo,hi]
    ax.bar(x+(i-2)*w,v,w,label=n,color=c,yerr=yerr,capsize=1.5,error_kw={"lw":0.6})
ax.axhline(0.5,color="k",ls="--",lw=0.6); ax.text(1.01,0.5,"chance",fontsize=6,ha="left",va="center",transform=ax.get_yaxis_transform())
ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_ylim(0,1); ax.set_ylabel("Image-level AUROC")
ax.legend(ncol=3,loc="upper center",bbox_to_anchor=(0.5,1.28),frameon=False,columnspacing=0.8,handlelength=1)
ax.grid(axis="y",alpha=.25); fig.tight_layout(); fig.savefig("figs/fig_auroc.png",bbox_inches="tight"); plt.close()
# Fig3 brightness
b=pd.read_csv(R+"results/additional_experiments/synthetic_brightness.csv")
fig,ax=plt.subplots(figsize=(3.4,1.9),dpi=300)
for c,l,m in zip(cats,lab,["o","s","^"]):
    d=b[b.Category==c]; ax.plot(d.BrightnessMultiplier,d.MSE_AUROC,marker=m,ms=3.5,lw=1,label=l)
ax.axhline(0.5,color="k",ls="--",lw=0.6); ax.set_xticks([0.75,1.0,1.25]); ax.set_xlabel("Brightness multiplier (test images only)")
ax.set_ylabel("AUROC (MSE score)"); ax.set_ylim(0.3,0.9); ax.legend(frameon=False,ncol=3,loc="upper center",bbox_to_anchor=(0.5,1.2)); ax.grid(alpha=.25)
fig.tight_layout(); fig.savefig("figs/fig_brightness.png",bbox_inches="tight"); plt.close()
# Fig4 GAN samples
fig,axs=plt.subplots(1,3,figsize=(3.4,1.35),dpi=300)
for ax,c,l in zip(axs,cats,lab):
    ax.imshow(Image.open(R+f"generated_images/gan_samples_{c}.png").convert("RGB")); ax.set_title(l,fontsize=7,pad=2); ax.axis("off")
fig.subplots_adjust(wspace=0.04,left=0.01,right=0.99,top=0.88,bottom=0.0); fig.savefig("figs/fig_gan.png",bbox_inches="tight",pad_inches=0.02); plt.close()
# Fig5 error analysis (vial rows 1 and 3)
im=Image.open(R+"results/additional_experiments/error_analysis_vial.png").convert("RGB"); W,H=im.size
rows=[im.crop((0,40,W,40+ (H-40)//4)), im.crop((0,40+2*((H-40)//4),W,40+3*((H-40)//4)))]
h=rows[0].size[1]; out=Image.new("RGB",(W,2*h),"white")
for i,r in enumerate(rows): out.paste(r,(0,i*h))
out.save("figs/fig_err.png")
# Fig1 pipeline
fig,ax=plt.subplots(figsize=(3.4,1.75),dpi=300); ax.set_xlim(0,10); ax.set_ylim(0,5.2); ax.axis("off")
def box(x,y,w,h,t,c="#e8eef7"):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.05",fc=c,ec="#333",lw=0.6)); ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=5.6)
def arr(x1,y1,x2,y2): ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=5,lw=0.6,color="#333"))
box(0.1,3.6,2.3,1.2,"AD2 train/good\n(normal only)"); box(3.0,3.6,2.3,1.2,"Preprocess\n128×128 RGB"); box(5.9,3.6,2.0,1.2,"CNN-AE\n(5 epochs)",c="#fde9d4"); box(8.3,3.6,1.6,1.2,"Ckpt per\ncategory")
arr(2.45,4.2,2.95,4.2); arr(5.35,4.2,5.85,4.2); arr(7.95,4.2,8.25,4.2)
box(0.1,1.7,2.3,1.2,"test_public\ngood / bad"); box(3.0,1.7,2.3,1.2,"Residual map\n(x−x̂)²",c="#fde9d4"); box(5.9,1.7,2.0,1.2,"Score: MSE /\nTop-k%"); box(8.3,1.7,1.6,1.2,"AUROC /\nAUPRO",c="#dff0d8")
arr(2.45,2.3,2.95,2.3); arr(5.35,2.3,5.85,2.3); arr(7.95,2.3,8.25,2.3); arr(9.1,3.55,4.15,2.95)
box(0.1,0.05,4.7,1.0,"Baselines: mean image, PCA-16\nBrightness test: ×0.75 / 1.0 / 1.25",c="#f2f2f2"); box(5.2,0.05,4.7,1.0,"Side study:\nDCGAN per category → FID",c="#efe3f5")
fig.savefig("figs/fig_pipeline.png",bbox_inches="tight",pad_inches=0.02); plt.close()
print("done")
