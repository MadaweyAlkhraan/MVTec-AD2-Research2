const fs=require('fs');
const d=require('docx');
const {Document,Packer,Paragraph,TextRun,ImageRun,Table,TableRow,TableCell,AlignmentType,WidthType,BorderStyle,SectionType,Footer,PageNumber,Tab,TabStopType,HeadingLevel,ShadingType}=d;
const FONT="Times New Roman";
const COLW=5040; // 3.5in
function runs(text,o={}){
  const out=[]; const re=/(\*\*[^*]+\*\*|\*[^*]+\*|_\{[^}]+\}|\^\{[^}]+\})/g;
  text.split(re).forEach(t=>{ if(!t) return;
    let p={font:FONT,size:o.size||20,bold:o.bold,italics:o.italics};
    if(t.startsWith("**")) out.push(new TextRun({...p,text:t.slice(2,-2),bold:true}));
    else if(t.startsWith("*")) out.push(new TextRun({...p,text:t.slice(1,-1),italics:true}));
    else if(t.startsWith("_{")) out.push(new TextRun({...p,text:t.slice(2,-1),subScript:true}));
    else if(t.startsWith("^{")) out.push(new TextRun({...p,text:t.slice(2,-1),superScript:true}));
    else out.push(new TextRun({...p,text:t}));
  }); return out;}
const P=(t,o={})=>new Paragraph({children:runs(t,o),alignment:o.align||AlignmentType.JUSTIFIED,spacing:{before:o.before||0,after:o.after===undefined?60:o.after,line:o.line||228},indent:o.indent,keepNext:o.keepNext,keepLines:o.keepLines});
const IP=(t,o={})=>P(t,{...o,indent:{firstLine:200}});
const H1=t=>new Paragraph({heading:HeadingLevel.HEADING_1,alignment:AlignmentType.CENTER,spacing:{before:140,after:60},keepNext:true,children:[new TextRun({text:t,font:FONT,size:20,allCaps:false})]});
const H2=t=>new Paragraph({heading:HeadingLevel.HEADING_2,alignment:AlignmentType.LEFT,spacing:{before:80,after:40},keepNext:true,children:[new TextRun({text:t,font:FONT,size:20,italics:true})]});
function pngSize(f){const b=fs.readFileSync(f);return [b.readUInt32BE(16),b.readUInt32BE(20)];}
function fig(file,widthPx,caption){
  const [w,h]=pngSize(file); const H=Math.round(widthPx*h/w);
  return [new Paragraph({alignment:AlignmentType.CENTER,keepNext:true,spacing:{before:60,after:20},children:[new ImageRun({type:"png",data:fs.readFileSync(file),transformation:{width:widthPx,height:H},altText:{title:caption.slice(0,40),description:caption,name:file}})]}),
   new Paragraph({alignment:AlignmentType.JUSTIFIED,spacing:{before:0,after:100,line:200},children:runs(caption,{size:16})})];}
const NB={style:BorderStyle.NONE,size:0,color:"FFFFFF"};
function table(num,title,rows,widths,o={}){
  const fs_=16; const trs=rows.map((r,i)=>new TableRow({cantSplit:true,tableHeader:i===0,children:r.map((c,j)=>{
    const top=(i===0)?{style:BorderStyle.SINGLE,size:8,color:"000000"}:NB;
    const bot=(i===0)?{style:BorderStyle.SINGLE,size:4,color:"000000"}:(i===rows.length-1?{style:BorderStyle.SINGLE,size:8,color:"000000"}:NB);
    const sep=(o.sepAfter||[]).includes(i)?{style:BorderStyle.SINGLE,size:2,color:"888888"}:bot;
    return new TableCell({width:{size:widths[j],type:WidthType.DXA},borders:{top,bottom:sep,left:NB,right:NB},margins:{top:20,bottom:20,left:40,right:40},
      children:[new Paragraph({alignment:j===0?AlignmentType.LEFT:AlignmentType.CENTER,spacing:{before:0,after:0,line:200},children:runs(String(c),{size:fs_,bold:i===0})})]});})}));
  return [
    new Paragraph({alignment:AlignmentType.CENTER,keepNext:true,spacing:{before:100,after:0},children:[new TextRun({text:"TABLE "+num,font:FONT,size:16})]}),
    new Paragraph({alignment:AlignmentType.CENTER,keepNext:true,spacing:{before:0,after:40,line:200},children:runs(title,{size:16})}),
    new Table({width:{size:widths.reduce((a,b)=>a+b,0),type:WidthType.DXA},columnWidths:widths,rows:trs}),
    new Paragraph({spacing:{before:0,after:60},children:[]})];}
function eq(parts,n){
  const ch=[new TextRun({children:[new Tab()],font:FONT,size:20})]; parts.forEach(p=>{ch.push(...runs(p,{}))}); ch.push(new TextRun({children:[new Tab()],font:FONT,size:20})); ch.push(new TextRun({text:"("+n+")",font:FONT,size:20}));
  return new Paragraph({tabStops:[{type:TabStopType.CENTER,position:2400},{type:TabStopType.RIGHT,position:COLW}],spacing:{before:20,after:60},children:ch});}
const REF=(n,t)=>new Paragraph({alignment:AlignmentType.JUSTIFIED,indent:{left:300,hanging:300},spacing:{before:0,after:20,line:200},children:[new TextRun({text:"["+n+"]\t",font:FONT,size:16}),...runs(t,{size:16})],tabStops:[{type:TabStopType.LEFT,position:300}]});

// ---------------- CONTENT ----------------
const title=new Paragraph({alignment:AlignmentType.CENTER,spacing:{before:0,after:120},children:[new TextRun({text:"Reconstruction-Based Anomaly Detection under Illumination Shift on MVTec AD 2: A Reproducible CNN Autoencoder and DCGAN Study on Three Categories",font:FONT,size:44,bold:true})]});
const authors=[
 new Paragraph({alignment:AlignmentType.CENTER,spacing:{after:0},children:[new TextRun({text:"[Author 1 Name]",font:FONT,size:22}),new TextRun({text:"        ",font:FONT,size:22}),new TextRun({text:"[Author 2 Name]",font:FONT,size:22})]}),
 new Paragraph({alignment:AlignmentType.CENTER,spacing:{after:0},children:[new TextRun({text:"[Department, University, City, Country]",font:FONT,size:18,italics:true})]}),
 new Paragraph({alignment:AlignmentType.CENTER,spacing:{after:160},children:[new TextRun({text:"[email1@university.edu]    [email2@university.edu]",font:FONT,size:18})]})];

const abs=new Paragraph({alignment:AlignmentType.JUSTIFIED,spacing:{after:60,line:216},children:[new TextRun({text:"Abstract—",font:FONT,size:18,bold:true,italics:true}),...runs("Industrial visual anomaly detection must stay reliable when illumination differs between training and deployment, a scenario emphasized by the MVTec AD 2 benchmark. We study this setting on three AD 2 categories (fruit jelly, vial, wallplugs) with a lecture-aligned convolutional autoencoder (CNN-AE) trained only on normal images. We ask whether a top-k pixel scoring rule and standard augmentation improve image-level AUROC, and whether the CNN-AE beats mean-image and PCA baselines. We also train a DCGAN per category and measure its fidelity with FID as a first step toward GAN-based augmentation. On the public test split, the CNN-AE reaches an AUROC of 0.75 on fruit jelly but stays at or below chance on vial (0.43) and wallplugs (0.50); a 16-component PCA baseline is better on all three categories (0.77, 0.69, 0.63). Top-k scoring raises AUROC by 0.02–0.10 and standard augmentation lowers it on two categories, but with 95% bootstrap intervals about 0.2 wide and single training runs, none of these differences is statistically established. A synthetic brightness test drops fruit-jelly AUROC from 0.75 to 0.47 at ×1.25. The DCGANs yield blurry samples (FID 216–444) and no GAN-augmented detector was trained, so we make no claim about GAN augmentation. We document limitations and release code and logs.",{size:18,bold:true})]});
const idx=new Paragraph({alignment:AlignmentType.JUSTIFIED,spacing:{after:80,line:216},children:[new TextRun({text:"Index Terms—",font:FONT,size:18,bold:true,italics:true}),...runs("anomaly detection, autoencoder, MVTec AD 2, illumination shift, generative adversarial network, Fréchet Inception Distance, reproducibility",{size:18,bold:true})]});

const body=[abs,idx,
H1("I. INTRODUCTION"),
IP("Visual inspection in manufacturing relies on models trained almost exclusively on defect-free samples, because defects are rare, diverse and costly to label. Unsupervised anomaly detectors therefore learn a model of normality and flag deviations from it [1], [2]. The MVTec AD 2 benchmark [2] was designed to expose weaknesses that earlier benchmarks hide, including changes in lighting between training and test data. Under such a shift a detector can mistake a global appearance change for a defect, or let a real defect pass unnoticed."),
IP("Reconstruction-based detectors, namely autoencoders (AEs) and generative adversarial networks (GANs), remain attractive low-resource references [4]–[10], yet their behavior under illumination shift is rarely compared with equally simple non-neural baselines. We study three AD 2 categories with a small CNN autoencoder and ask: **RQ1** does the CNN-AE outperform a mean-image and a PCA baseline? **RQ2** does a top-k pixel scoring rule improve on whole-image MSE? **RQ3** does standard augmentation improve detection? **RQ4** how sensitive is detection to a controlled brightness change of the test images? A secondary question is whether a DCGAN can synthesize faithful normal images (measured by FID), which we regard as a prerequisite for GAN-based augmentation."),
IP("Our contributions are: (i) a one-factor-at-a-time comparison of scoring rule, augmentation and test brightness on three categories with image- and pixel-level metrics and bootstrap intervals; (ii) a negative result: a 16-component PCA baseline is at least as good as the CNN-AE on every category; (iii) an audit of our own protocol that states which comparisons are controlled and which are confounded; and (iv) released code, logs and licensing statements. We did **not** train a GAN-augmented detector, so no claim about GAN augmentation is made."),
H1("II. RELATED WORK"),
IP("*Datasets.* MVTec AD [14] introduced object and texture categories with pixel-accurate defect masks. Its successor, AD 2 [2], targets more demanding scenarios, with lighting variation and additional test splits (test_private, test_private_mixed)."),
IP("*Reconstruction-based detection.* An AE trained on normal data is expected to reconstruct anomalies poorly. Bergmann et al. [4] showed that per-pixel L2 losses are sub-optimal and proposed a structural-similarity loss; memory-augmented AEs [11] constrain the latent space so that anomalies cannot be reconstructed “too well”. Our AE is intentionally plain, to serve as a transparent reference."),
IP("*GAN-based detection and augmentation.* AnoGAN [8] and f-AnoGAN [9] score images by their distance to a learned generator manifold, and GANomaly [10] adds adversarial encoder–decoder training. Generators can also synthesize training data, which requires fidelity usually assessed with FID [7]; FID is biased at small sample sizes [20]. DCGAN [6] and label smoothing [18] are the training recipes we follow."),
IP("*Feature-based methods and metrics.* Student–teacher networks [3], PaDiM [12] and PatchCore [13] dominate MVTec AD; we do not compare with them because we restrict ourselves to lecture-aligned models and a CPU budget. Image-level AUROC [17] and the per-region-overlap (PRO) metric [1], [14] are standard, and the bootstrap [16] gives interval estimates for small test sets."),
IP("*Gap.* Small-scale studies rarely report classical baselines next to a neural AE, a scoring-rule ablation, an explicit illumination perturbation and a candid account of confounds in GAN-quality comparisons. We address this gap on three AD 2 categories."),
H1("III. DATASET AND PROBLEM FORMULATION"),
H2("A. Data"),
IP("MVTec AD 2 [2] is provided by MVTec Software GmbH under CC BY-NC-SA 4.0; we obtained fruit_jelly, vial and wallplugs from the official download and do not redistribute images. Each category has train (normal only), validation, test_public (good and bad images with pixel masks), test_private and test_private_mixed; we use only train and test_public. Table I lists the counts. Bad images form the majority of test_public (75%, 75% and 60%), so a constant predictor has AUROC 0.5 and accuracy would be misleading; we report AUROC. The suffixes regular, overexposed and shift_1 in mask file names indicate that test_public mixes several capture conditions; we did not stratify by them (Section VII)."),
...table("I","Image counts per category (official splits). Validation was not used.",[["Category","Train","Val.","Test good","Test bad","% bad"],["fruit_jelly","263","37","20","60","75"],["vial","291","41","35","105","75"],["wallplugs","293","33","60","90","60"]],[1300,700,640,900,900,600]),
H2("B. Problem formulation"),
IP("Let *x* ∈ [0,1]^{3×128×128} be a resized image. The detector is trained on normal images only and assigns an anomaly score *s*(*x*); label 1 denotes a bad image. Image-level performance is the AUROC of *s* over test_public. For pixel-level evaluation the per-pixel residual *e*_{x}(*p*) of Section IV-B is used as pixel score against the ground-truth mask (normal images receive an all-zero mask)."),
H1("IV. PROPOSED METHOD"),
IP("The study fixes one lecture-aligned model (CNN-AE) and varies one factor at a time: the scoring rule (E1), the training augmentation (E2) and the test brightness (E3). The pipeline is shown in Fig. 1. The specific contribution beyond applying a standard model is this controlled-factor analysis together with classical baselines, mask-based evaluation and a protocol audit; we do not propose a new architecture."),
...table("II","Controlled experiments. Each changes one factor.",[["Exp.","Factor changed","Held fixed","Metric"],["E1","Score: MSE, Top-1/5/10%","Checkpoint, data","Image AUROC"],["E2","Training: plain vs. augmented","Architecture, optimizer, 5 epochs","Image AUROC"],["E3","Test brightness ×0.75/1/1.25","Checkpoint, MSE score","Image AUROC"],["B","Method: mean, PCA, CNN-AE","Data, test set","Image AUROC"]],[500,1600,1700,1240]),
...fig("figs/fig_pipeline.png",326,"Fig. 1. Experimental pipeline. One CNN-AE per category is trained on normal images; test images are scored by residual-based rules and compared with two classical baselines."),
H2("A. CNN autoencoder"),
IP("The encoder has three 3×3 convolutions with stride 2 (16, 32, 64 channels, ReLU), giving a 64×16×16 bottleneck (16,384 values, one third of the 49,152 input values). The decoder mirrors it with three 4×4 transposed convolutions (32, 16, 3 channels), a sigmoid output and 65,363 parameters in total. Training minimizes pixel-wise MSE with Adam [15]."),
H2("B. Scoring rules (E1)"),
IP("With *x̂* the reconstruction, let the per-pixel residual be"),
eq(["*e*_{x}(*p*) = (1/3) Σ_{c} (*x*_{c}(*p*) − *x̂*_{c}(*p*))²"],1),
IP("The whole-image score is the mean residual, and the top-k score averages the largest *k*% of residuals (set *T*_{k}):"),
eq(["*s*_{mse}(*x*) = (1/|Ω|) Σ_{p∈Ω} *e*_{x}(*p*)"],2),
eq(["*s*_{top-k}(*x*) = (1/|*T*_{k}|) Σ_{p∈Tₖ} *e*_{x}(*p*)"],3),
IP("The motivation is that defects occupy few pixels, so averaging over the whole image dilutes them. We evaluate *k* ∈ {1, 5, 10} on the *same* checkpoint, so E1 changes only the scoring rule."),
H2("C. Standard augmentation (E2)"),
IP("The augmented model uses identical architecture, optimizer and schedule but trains with random horizontal and vertical flips (*p* = 0.5), rotation within ±10° and brightness/contrast jitter of 0.15."),
H2("D. Baselines"),
IP("Two training-free references are fit on the normal training images downsampled to 32×32 RGB: the *mean normal image* (score = MSE to the mean) and *PCA* with 16 components (score = MSE to the PCA reconstruction, randomized SVD, seed 42). The majority-class predictor is trivial (AUROC 0.5)."),
H2("E. DCGAN and FID"),
IP("A DCGAN [6] is trained per category on the normal training images. The generator maps a 100-d latent vector through five (64×64 variant) or six (128×128 variant) transposed-convolution blocks with batch normalization; the discriminator mirrors it with LeakyReLU. Fidelity is measured by FID [7] on 2048-d Inception pool features, 100 real versus 100 generated images."),
H1("V. EXPERIMENTAL SETUP"),
H2("A. Protocol"),
IP("Models are trained on train/good and evaluated on test_public, respecting the official splits. The validation split was not used: configurations were fixed *a priori* (no tuning), but the comparisons in E1–E3 were examined on test_public, so they are exploratory and not a held-out confirmation. An exact-duplicate check (SHA-256 of file bytes) between train and test images found zero overlaps in each category; near-duplicate or shared-source leakage was not assessed."),
...table("III","Training configurations.",[["Setting","CNN-AE / +Aug","DCGAN (10-ep. / 50-ep.)"],["Input size","128×128 RGB","64×64 / 128×128"],["Epochs","5","10 / 50"],["Batch size","8","16"],["Optimizer","Adam, lr 1e-3","Adam, lr 2e-4, β=(0.5, 0.999)"],["Loss","MSE","BCE-with-logits (real label 1.0 / 0.9)"],["Seeds","not fixed","not fixed"],["Device","CPU","CPU / CPU or GPU^{†}"]],[1350,1500,2190]),
IP("^{†}The 50-epoch GAN notebook selects CUDA if available; the device actually used was not recorded.",{size:16,after:60}),
H2("B. Compute and environment"),
IP("CNN experiments ran on a Windows PC, CPU only (Intel64 Family 6 Model 154) with Python 3.11.18, PyTorch [19] 2.15.0+cpu, torchvision 0.29.2, scikit-learn 1.9.1 and NumPy 2.4.6. Wall-clock training times of the AE and GAN runs were not recorded. The PCA baseline fits in 0.3–0.4 s per category and the mean-image pipeline (including image loading) takes 12–29 s. Final-epoch training losses were recorded (baseline / augmented): 0.0046 / 0.0142 (fruit jelly), 0.0099 / 0.0146 (vial) and 0.0070 / 0.0074 (wallplugs); per-epoch learning curves were not saved."),
H2("C. Metrics and uncertainty"),
IP("We report image-level AUROC, pixel-level AUROC pooled over all pixels at 128×128 (masks resized with nearest neighbor), and an *approximate* AUPRO: connected defect regions, a grid of 151 thresholds taken from quantiles of normal-pixel scores, integration up to FPR 0.30, no official benchmark code. Uncertainty is a stratified bootstrap (500 resamples of good and bad test images) of a fixed checkpoint; it captures test-set sampling noise but **not** training-seed variance."),
H2("D. Two evaluation pipelines"),
IP("The original evaluation notebooks resize with Pillow’s default resampling and average the residual over all values; the later analysis notebook resizes bilinearly and averages channels first. On identical checkpoints this changes AUROC by up to 0.017 (e.g., vial MSE 0.4155 vs 0.4327). We report the later pipeline in Tables IV and VI because it contains the baselines, ablations and intervals, and the original values in Table V for reconciliation; the two are never pooled."),
H1("VI. RESULTS AND DISCUSSION"),
H2("A. Baselines versus CNN-AE (RQ1)"),
IP("Table IV and Fig. 2 give image-level AUROC. On fruit jelly the CNN-AE (0.754) and PCA (0.766) are close and both beat the mean image (0.718). On vial and wallplugs the CNN-AE is at or below chance (0.433, 0.500) whereas PCA reaches 0.694 and 0.626. The bootstrap interval of the CNN-AE on vial, [0.33, 0.55], lies entirely below the PCA point estimate; intervals for PCA were not computed, so this is suggestive rather than a tested difference. The data therefore do not support the hypothesis that the CNN-AE outperforms simple baselines."),
...table("IV","Image-level AUROC on test_public (single run, later pipeline). Last row: 95% bootstrap CI of CNN-AE MSE.",[["Method","Fruit jelly","Vial","Wallplugs"],["Mean image","0.718","0.522","0.518"],["PCA-16","0.766","0.694","0.626"],["CNN-AE, MSE","0.754","0.433","0.500"],["CNN-AE, Top-1%","0.777","0.534","0.529"],["CNN-AE, Top-5%","0.769","0.439","0.517"],["CNN-AE, Top-10%","0.773","0.424","0.514"],["CNN-AE+Aug, MSE","0.603","0.390","0.509"],["CNN-AE+Aug, Top-1%","0.626","0.373","0.523"],["CNN-AE+Aug, Top-5%","0.670","0.350","0.518"],["CNN-AE+Aug, Top-10%","0.676","0.366","0.517"],["CI of CNN-AE MSE","[0.63, 0.86]","[0.33, 0.55]","[0.40, 0.59]"]],[1740,1100,1100,1100],{sepAfter:[2,6]}),
...fig("figs/fig_auroc.png",326,"Fig. 2. Image-level AUROC by category. Error bars (95% bootstrap CI) are available only for CNN-AE (MSE). Dashed line: chance."),
H2("B. Scoring rule (RQ2, E1)"),
IP("On the baseline checkpoint, Top-1% raises AUROC over MSE by +0.022 (fruit jelly), +0.101 (vial) and +0.029 (wallplugs). The original pipeline agrees in sign: 0.7533→0.7683, 0.4155→0.4835 and 0.4956→0.5122. On the augmented checkpoint the effect is mixed (+0.023, −0.018, +0.013 for Top-1%). Because the gains are small relative to interval widths of about 0.2, because *k* was explored on the test set, and because vial stays near 0.5 even after the best rule, we regard RQ2 as inconclusive."),
...table("V","Original pipeline (default Pillow resize), AUROC of the same checkpoints.",[["Category","MSE","Top-1%","Aug MSE","Aug Top-1%"],["fruit_jelly","0.753","0.768","0.604","0.613"],["vial","0.416","0.484","0.355","0.350"],["wallplugs","0.496","0.512","0.503","0.517"]],[1240,950,950,950,950]),
H2("C. Augmentation (RQ3, E2)"),
IP("Standard augmentation lowered MSE-score AUROC on fruit jelly (−0.152) and vial (−0.043) and changed wallplugs by +0.010; the original pipeline shows the same signs (−0.149, −0.061, +0.007). Final training loss with augmentation is higher on fruit jelly (0.0142 vs. 0.0046), so under-fitting within five epochs is a plausible, untested explanation; another is that flips and rotations create poses that never occur at inspection time. With one uncontrolled training run per setting we cannot separate the augmentation effect from initialization variance, and we do not claim that augmentation hurts in general."),
H2("D. Illumination sensitivity (RQ4, E3)"),
IP("Scaling test-image intensity by 0.75, 1.0 and 1.25 (clipped to [0,1]; training data unchanged) gives Fig. 3. Fruit jelly is highly sensitive and non-monotonic: AUROC is 0.798, 0.754 and 0.468, so a ×1.25 shift erases the detection signal. Vial (0.461, 0.433, 0.453) and wallplugs (0.491, 0.500, 0.528) stay near chance, so brightness is not what limits them. This perturbation is synthetic and is **not** the official AD 2 lighting evaluation."),
...fig("figs/fig_brightness.png",326,"Fig. 3. Sensitivity of AUROC (MSE score) to a synthetic brightness multiplier applied to test images."),
H2("E. Pixel-level localization"),
...table("VI","Pixel-level AUROC and approximate AUPRO (FPR ≤ 0.30) of the CNN-AE (MSE residual map).",[["Category","Pixel AUROC","AUPRO (approx.)","Regions"],["fruit_jelly","0.952","0.457","296"],["vial","0.764","0.372","177"],["wallplugs","0.725","0.391","132"]],[1400,1200,1500,940]),
IP("Pixel AUROC is much higher than image AUROC, but it is pooled over millions of mostly normal pixels and is therefore optimistic for small defects; the lower AUPRO (0.37–0.46) is the more informative figure. The residual maps highlight edges and fine texture (Fig. 5), which explains moderate localization despite weak image-level ranking."),
H2("F. GAN fidelity"),
...table("VII","FID (lower is better), 100 real vs. 100 generated images. The two runs differ in several factors.",[["Category","10-ep., 64×64","50-ep., 128×128"],["fruit_jelly","216.6","315.4"],["vial","284.8","344.5"],["wallplugs","444.0","431.3"]],[1700,1670,1670]),
...fig("figs/fig_gan.png",326,"Fig. 4. Samples from the 50-epoch DCGAN (16 per category)."),
IP("All FID values exceed 200, which indicates poor fidelity. Fruit-jelly samples (Fig. 4) reproduce color and layout but are blurry; vial samples capture the silhouette but not the printed code; wallplugs samples are dark, noise-like patterns, a clear failure. The two runs in Table VII differ in resolution, epochs, label smoothing and FID preprocessing, and the notebook flow suggests that the real reference images saved for the first run (64×64) were reused for the second, so the FID increase for two categories cannot be attributed to any single factor. Moreover, FID with 100 images and 2048-d features is strongly biased [20]. FID measures fidelity only; it says nothing about detection performance."),
H2("G. Error analysis"),
IP("In vial (Fig. 5), the highest-scoring *normal* images contain dense code and bubble textures that a 65k-parameter AE cannot reproduce (MSE ≈ 0.010), whereas the lowest-scoring *bad* images are smooth and texture-poor (MSE ≈ 0.005). The score thus tracks image complexity rather than defects, which would explain AUROC below 0.5. In wallplugs, the saved score histograms (baseline and augmented models) show bimodal normal-image scores, a cluster near 0.002 and a broad mode up to 0.010, suggesting several appearance modes, possibly lighting, which we did not verify; these histograms were produced by notebook cells that reuse a global score variable and should be regenerated with the released script. The 16×16×64 bottleneck is also weakly compressive (one third of the input), so defects can be reconstructed too well; this was not ablated."),
...fig("figs/fig_err.png",326,"Fig. 5. Vial. Top: highest-scoring normal image (false positive). Bottom: lowest-scoring bad image (false negative). Columns: input, reconstruction, residual."),
H2("H. Summary of hypotheses"),
IP("Table VIII relates each hypothesis to the evidence. Only H1–H4 could be examined; H5 is future work."),
...table("VIII","Outcome of each hypothesis.",[["Hypothesis","Outcome"],["H1: CNN-AE beats mean-image and PCA","Not supported; PCA ≥ CNN-AE on all three"],["H2: Top-k beats whole-image MSE","Small gains; inconclusive (CI ≈ 0.2)"],["H3: Standard augmentation helps","Not supported; lower on 2 of 3, one run"],["H4: Detection is stable to brightness","Not supported on fruit jelly; others at chance"],["H5: GAN augmentation helps","Not tested"]],[2500,2540]),
H1("VII. LIMITATIONS AND ETHICAL CONSIDERATIONS"),
IP("*Scope.* The central hypothesis of GAN-augmented detection under illumination shift was not tested; only generator fidelity was measured. *Statistics.* Each setting is a single, unseeded training run, the test sets are small (20–60 normal images), and bootstrap intervals ignore training variance; all differences in Tables IV and VII should be read as descriptive. *Design.* The validation split was unused, the scoring rule and comparisons were examined on the test set, and two evaluation pipelines differ slightly. *Model.* The AE is small, trained for five epochs without tuning, and only final-epoch losses were kept. *Lighting.* Brightness scaling is not the official lighting protocol, test_public was not stratified by its real capture conditions, and AUPRO is approximate. *Leakage.* Only exact duplicates were checked. *FID.* Small-sample and confounded (Section VI-F)."),
IP("*Ethics and data use.* The images show industrial objects and contain no personal data. The dataset is CC BY-NC-SA 4.0; we use it for non-commercial research, credit MVTec [2], and do not redistribute images. A detector with AUROC near 0.5 must not be used for quality control, where missed defects have safety and cost consequences. Synthetic images must be labeled as such to avoid being mistaken for real inspection data. Code, configurations, result tables and the reproducibility and attribution statements accompany this paper."),
IP("*Threats to validity.* Internal: unseeded single runs, scoring rule explored on the test set, and differing preprocessing across notebooks may inflate or hide effects. Construct: image-level AUROC on a small public test split, synthetic brightness and approximate AUPRO are proxies for the official AD 2 evaluation, and FID with 100 images is a noisy proxy for generator quality. External: three categories, one small architecture and five epochs do not generalize to other categories or stronger models."),
IP("*Reproducibility and licensing.* The repository contains the preparation, training, evaluation and GAN notebooks, the result CSV files, the environment record and a requirements file. The CNN checkpoints and GAN generators are stored per category. Because training seeds were not fixed, a fresh run will not reproduce our numbers exactly; the evaluation seed (42) governs only PCA and the bootstrap. We therefore added seeded scripts for multi-seed training with per-epoch loss logging, a controlled FID protocol on held-out images, per-lighting-condition evaluation and regeneration of score histograms; they were prepared after the experiments reported here and their outputs are **not** part of this paper’s results. Images remain subject to CC BY-NC-SA 4.0 and are not redistributed; any derived material must keep attribution and the non-commercial, share-alike terms. The dataset must be cited as [2]."),
H1("VIII. CONCLUSION"),
IP("On three AD 2 categories, a small CNN autoencoder detected anomalies only on fruit jelly and was matched or beaten by a 16-component PCA on every category. Top-k scoring gave small, inconclusive gains; standard augmentation lowered AUROC on two categories; a synthetic brightness increase removed the fruit-jelly signal; and DCGAN samples were of low fidelity. The evidence does not support claims that augmentation or GAN synthesis improve detection. Next steps are multi-seed training with fixed seeds and learning curves, evaluation stratified by the real lighting conditions in test_public, a validation-based protocol, a higher-capacity or stronger-prior reconstruction model, and a GAN-augmented detector trained and evaluated under the same protocol as the baselines."),
H1("REFERENCES"),
REF(1,"P. Bergmann, M. Fauser, D. Sattlegger and C. Steger, “MVTec AD—A comprehensive real-world dataset for unsupervised anomaly detection,” in *Proc. IEEE/CVF CVPR*, 2019, pp. 9592–9600."),
REF(2,"L. Heckler-Kram, J.-H. Neudeck, U. Scheler, R. König and C. Steger, “The MVTec AD 2 dataset: Advanced scenarios for unsupervised anomaly detection,” *Int. J. Comput. Vis.*, vol. 134, no. 4, 2026, doi: 10.1007/s11263-026-02743-0."),
REF(3,"P. Bergmann, M. Fauser, D. Sattlegger and C. Steger, “Uninformed students: Student–teacher anomaly detection with discriminative latent embeddings,” in *Proc. IEEE/CVF CVPR*, 2020, pp. 4183–4192."),
REF(4,"P. Bergmann, S. Löwe, M. Fauser, D. Sattlegger and C. Steger, “Improving unsupervised defect segmentation by applying structural similarity to autoencoders,” in *Proc. VISAPP*, 2019, pp. 372–380."),
REF(5,"I. Goodfellow *et al.*, “Generative adversarial nets,” in *Proc. NIPS*, 2014, pp. 2672–2680."),
REF(6,"A. Radford, L. Metz and S. Chintala, “Unsupervised representation learning with deep convolutional generative adversarial networks,” in *Proc. ICLR*, 2016."),
REF(7,"M. Heusel, H. Ramsauer, T. Unterthiner, B. Nessler and S. Hochreiter, “GANs trained by a two time-scale update rule converge to a local Nash equilibrium,” in *Proc. NIPS*, 2017, pp. 6626–6637."),
REF(8,"T. Schlegl, P. Seeböck, S. M. Waldstein, U. Schmidt-Erfurth and G. Langs, “Unsupervised anomaly detection with generative adversarial networks to guide marker discovery,” in *Proc. IPMI*, 2017, pp. 146–157."),
REF(9,"T. Schlegl, P. Seeböck, S. M. Waldstein, G. Langs and U. Schmidt-Erfurth, “f-AnoGAN: Fast unsupervised anomaly detection with generative adversarial networks,” *Med. Image Anal.*, vol. 54, pp. 30–44, 2019."),
REF(10,"S. Akçay, A. Atapour-Abarghouei and T. P. Breckon, “GANomaly: Semi-supervised anomaly detection via adversarial training,” in *Proc. ACCV*, 2018, pp. 622–637."),
REF(11,"D. Gong *et al.*, “Memorizing normality to detect anomaly: Memory-augmented deep autoencoder for unsupervised anomaly detection,” in *Proc. IEEE/CVF ICCV*, 2019, pp. 1705–1714."),
REF(12,"T. Defard, A. Setkov, A. Loesch and R. Audigier, “PaDiM: A patch distribution modeling framework for anomaly detection and localization,” in *Proc. ICPR Workshops*, 2021, pp. 475–489."),
REF(13,"K. Roth, L. Pemula, J. Zepeda, B. Schölkopf, T. Brox and P. Gehler, “Towards total recall in industrial anomaly detection,” in *Proc. IEEE/CVF CVPR*, 2022, pp. 14318–14328."),
REF(14,"P. Bergmann, K. Batzner, M. Fauser, D. Sattlegger and C. Steger, “The MVTec anomaly detection dataset: A comprehensive real-world dataset for unsupervised anomaly detection,” *Int. J. Comput. Vis.*, vol. 129, pp. 1038–1059, 2021."),
REF(15,"D. P. Kingma and J. Ba, “Adam: A method for stochastic optimization,” in *Proc. ICLR*, 2015."),
REF(16,"B. Efron and R. J. Tibshirani, *An Introduction to the Bootstrap*. New York, NY, USA: Chapman & Hall, 1993."),
REF(17,"T. Fawcett, “An introduction to ROC analysis,” *Pattern Recognit. Lett.*, vol. 27, no. 8, pp. 861–874, 2006."),
REF(18,"T. Salimans, I. Goodfellow, W. Zaremba, V. Cheung, A. Radford and X. Chen, “Improved techniques for training GANs,” in *Proc. NIPS*, 2016, pp. 2234–2242."),
REF(19,"A. Paszke *et al.*, “PyTorch: An imperative style, high-performance deep learning library,” in *Proc. NeurIPS*, 2019, pp. 8024–8035."),
REF(20,"M. J. Chong and D. Forsyth, “Effectively unbiased FID and Inception Score and where to find them,” in *Proc. IEEE/CVF CVPR*, 2020, pp. 6070–6079."),
];

const doc=new Document({
 creator:"Authors",title:"MVTec AD 2 IEEE Paper",
 styles:{default:{document:{run:{font:FONT,size:20}}},
  paragraphStyles:[
   {id:"Heading1",name:"Heading 1",basedOn:"Normal",next:"Normal",quickFormat:true,run:{font:FONT,size:20},paragraph:{spacing:{before:140,after:60},keepNext:true,outlineLevel:0}},
   {id:"Heading2",name:"Heading 2",basedOn:"Normal",next:"Normal",quickFormat:true,run:{font:FONT,size:20,italics:true},paragraph:{spacing:{before:80,after:40},keepNext:true,outlineLevel:1}}]},
 sections:[
  {properties:{page:{size:{width:12240,height:15840},margin:{top:1080,bottom:1440,left:900,right:900}},column:{count:1}},
   footers:{default:new Footer({children:[new Paragraph({alignment:AlignmentType.CENTER,children:[new TextRun({children:[PageNumber.CURRENT],font:FONT,size:18})]})]})},
   children:[title,...authors]},
  {properties:{type:SectionType.CONTINUOUS,page:{size:{width:12240,height:15840},margin:{top:1080,bottom:1440,left:900,right:900}},column:{count:2,space:360,equalWidth:true}},
   footers:{default:new Footer({children:[new Paragraph({alignment:AlignmentType.CENTER,children:[new TextRun({children:[PageNumber.CURRENT],font:FONT,size:18})]})]})},
   children:body}
 ]});
Packer.toBuffer(doc).then(b=>{fs.writeFileSync("/home/claude/paper/paper.docx",b);console.log("ok");});
