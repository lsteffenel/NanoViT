# Phase 0 — Harnais de benchmark NanoViT sur DGX Spark

Objectif : disposer d'un banc de mesure reproductible (accuracy, paramètres, MAdds, latence GPU/CPU)
avant de tester les stratégies d'allègement (A : convolutions atrous, B : Model Carving).

## 0. Environnement (DGX Spark, 1 GPU GB10)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # build CUDA
pip install -r phase0/requirements.txt
nvidia-smi        # verifier le GPU
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## 1. Données

- **Imagenette** (recommandé pour itérer vite, 10 classes) : torchvision télécharge tout seul
  (`--data_set IMNETTE --data_path ./data/imagenette`).
- **CIFAR-100** : `--data_set CIFAR --data_path ./data/cifar` (téléchargement auto).
  Attention : le modèle exige `--input_size 256` (le pool final est `AvgPool2d(input_size//32)`,
  seule la résolution 256 tombe juste sur une carte 8x8 -> 1x1). Les images 32x32 sont upsamplees
  par le transform.
- **ImageNet-1k** : `--data_set IMNET --data_path /chemin/imagenet` avec `train/` et `val/`.

## 2. Entraîner les baselines (3 seeds chacune)

DGX Spark = 1 GPU : laisser `NPROC=1` (lancement `python main.py` direct).

```bash
for SEED in 0 1 2; do
  MODEL=MobileViTv4_XXS        DATA_SET=IMNETTE DATA_PATH=./data/imagenette SEED=$SEED phase0/train.sh
  MODEL=MobileViTv4_XS         DATA_SET=IMNETTE DATA_PATH=./data/imagenette SEED=$SEED phase0/train.sh
  MODEL=MobileViTv4_linear_XXS DATA_SET=IMNETTE DATA_PATH=./data/imagenette SEED=$SEED phase0/train.sh
  MODEL=MobileViTv4_flat_XXS   DATA_SET=IMNETTE DATA_PATH=./data/imagenette SEED=$SEED phase0/train.sh
done
```

Chaque run produit `outputs/<data>_<model>_s<seed>/` avec `checkpoint-best.pth`,
`checkpoint-<epoch>.pth` et `log.txt` (une ligne JSON par époque, clés `test_acc1`, `test_acc5`).
Recette : AdamW lr 6e-3 (batch effectif 256x2), cosine + 20 warmup, mixup 0.8 / cutmix 1.0,
label smoothing 0.1, RandAugment, random erasing 0.25, drop_path 0.1, AMP. Tout est surchargeable
par variables d'environnement (voir l'en-tête de `phase0/train.sh`).

## 3. Évaluer un run en mode reparamétrisé (coût réel de déploiement)

```bash
MODEL=MobileViTv4_XXS OUT=outputs/imagenette_mobilevitv4_xxs_s0 \
  DATA_SET=IMNETTE DATA_PATH=./data/imagenette phase0/eval.sh
```

`main.py --eval` reparametrise automatiquement les blocs `conv_rep` (fusion RepVGG/MobileOne)
puis affiche `[REAL] number of params after reparameterization`, `[REAL] MAdds after
reparameterization` et l'accuracy top-1. Log : `$OUT/eval_reparam.log`.

## 4. Benchmark params / MAdds / latence (GPU + CPU)

```bash
# Sans checkpoint (poids, FLOPs, latence brute)
phase0/run_bench.sh                                   # -> phase0/results/bench_<date>.csv

# Avec accuracy des runs entraînés (cherche outputs/<model>/checkpoint-best.pth)
CKPT_DIR=outputs DATA_SET=IMNETTE DATA_PATH=./data/imagenette phase0/run_bench.sh
```

La latence est mesurée sur le modèle **reparamétrisé** : bs=1 et bs=256 sur GPU, bs=1 sur CPU
(warmup + itérations moyennées, `torch.cuda.synchronize`). MAdds via fvcore, en mode train et
reparamétrisé.

## 5. Agréger les résultats

```bash
python phase0/aggregate.py --outputs_dir outputs --out phase0/results/summary.md
```

Produit un tableau markdown trié par MAdds reparamétrisés : run, modèle, acc1/acc5 (meilleure époque
du `log.txt`), params, MAdds, latence GPU/CPU.

## 6. Arborescence produite

```
outputs/<data>_<model>_s<seed>/
  checkpoint-best.pth  checkpoint-<epoch>.pth  log.txt  train.log  eval_reparam.log
phase0/results/
  bench_<date>.csv     summary.md
```

## 7. Phase A — variantes atrous (implémenté)

Nouvelles variantes enregistrées dans `models/nanovit.py` (classe `MobileViTv4_atrous`) :

| modèle | variante |
|---|---|
| `MobileViTv4_XXS_dil2` / `_dil3` | dilation 2 / 3 sur les dw 7x7 du backbone (mbv2) |
| `MobileViTv4_XXS_localdil2` | dilation 2 sur les convs locales 3x3 des blocs MVIT |
| `MobileViTv4_XXS_nostage2` | bloc MVIT stage 8x8 (mvit[2]) remplacé par conv dilatée 7x7 (d=2) |
| `MobileViTv4_XXS_nostage02` | mvit[0] (le plus coûteux, 256 tokens) + mvit[2] remplacés par convs dilatées |
| `MobileViTv4_XXS_convonly` | les 3 blocs MVIT remplacés par convs dilatées (CNN pur) |

La dilation ne change ni params ni MAdds (mêmes MACs, champ récepteur plus grand) ;
le remplacement de blocs MVIT réduit fortement les MAdds (plus d'attention).

```bash
# entraînement, 3 seeds (priorisez les 4 premières variantes de models_zoo_atrous.txt)
for SEED in 0 1 2; do
  for M in $(grep -v '^#' phase0/models_zoo_atrous.txt); do
    MODEL=$M DATA_SET=IMNETTE DATA_PATH=./data/imagenette SEED=$SEED phase0/train.sh
  done
done

# benchmark (poids/MAdds/latence, puis + accuracy via CKPT_DIR)
MODELS_FILE=phase0/models_zoo_atrous.txt CSV=phase0/results/bench_atrous.csv phase0/run_bench.sh
CKPT_DIR=outputs MODELS_FILE=phase0/models_zoo_atrous.txt DATA_SET=IMNETTE DATA_PATH=./data/imagenette \
  CSV=phase0/results/bench_atrous_ckpt.csv phase0/run_bench.sh

# agrégation
python phase0/aggregate.py --outputs_dir outputs --bench_csv phase0/results/bench_atrous_ckpt.csv \
  --out phase0/results/summary_phaseA.md
```

## 8. Phase B — Model Carving (implémenté, branche vibe/phaseb-carving-a2cd14)

Périmètre v1 : **portes scalaires sur les 3 blocs MVIT entiers** (`gated_mvit_block` dans
`models/nanovit.py`, classe `MobileViTv4_carve`, factories `MobileViTv4_XXS_carve` / `_XS_carve`).

- Chaque bloc a une porte `g` (init 0.1) ; écriture normalisée `x + g * (block(x)-x)/||.||`.
- Pression (article 2611.27962, reformulée en budget d'images) : `pi_i = lambda * ln(1 + rho*phi_i/(1-phi_i))`,
  `rho` = fraction d'images restante, `phi_i` = fraction des FLOPs/image du bloc (fvcore), pénalité
  log `(pi/ln20)*ln(g)` appliquée hors autograd : après chaque pas Adam, on soustrait
  `P'(g)/(sqrt(s_hat)+eps)` à la porte (dénominateur Adam de la porte, règle exacte de l'article)
  puis clip à 0. Pression coupée pendant le warmup (CARVE_WARMUP_EPOCHS) et les 20 % dernières
  époques (cooldown LR). Porte à 0 -> bloc **skippé** dans le forward (vrai gain de FLOPs).
- Les portes sont loguées chaque époque (`Epoch N gates: [...]` + clé `gates` dans `log.txt`).

```bash
# smoke test (20 époques) : vérifier "Carving enabled: phi=..." et l'évolution des gates
MODEL=MobileViTv4_XS_carve CARVE=true CARVE_LAMBDA=0.1 DATA_SET=IMNETTE DATA_PATH=./data/imagenette \
  SEED=0 EPOCHS=20 phase0/train.sh

# run complet : lambda sweep d'abord en seed 0, puis 3 seeds sur le meilleur lambda
for LAM in 0.001 0.005 0.01 0.02 0.05; do
  MODEL=MobileViTv4_XS_carve CARVE=true CARVE_LAMBDA=$LAM DATA_SET=IMNETTE DATA_PATH=./data/imagenette \
    SEED=0 OUT=outputs/imnette_xs_carve_l${LAM}_s0 phase0/train.sh
done
# puis SEED=1,2 sur le lambda retenu

# éval : les blocs à porte 0 sont skippés -> [REAL] MAdds reflète le graphe sculpté
MODEL=MobileViTv4_XS_carve OUT=outputs/imnette_xs_carve_l0.1_s0 DATA_SET=IMNETTE DATA_PATH=./data/imagenette phase0/eval.sh

# bench + agrégation (zoo carve)
MODELS_FILE=phase0/models_zoo_carve.txt CSV=phase0/results/bench_carve.csv phase0/run_bench.sh
CKPT_DIR=outputs MODELS_FILE=phase0/models_zoo_carve.txt DATA_SET=IMNETTE DATA_PATH=./data/imagenette \
  CSV=phase0/results/bench_carve_ckpt.csv phase0/run_bench.sh
```

Comparaisons à iso-coût : XXS dense (93.11 %, 0.249 G) comme « shallower » ; pruning post-hoc +
finetune et distillation à ajouter en itération 2.

## 9. Phase A2 — PixelUnshuffle + conv 1x1 (à tester après le sweep carve)

Variantes `MobileViTv4_pixunshuffle` (`models/nanovit.py`) : les downsamplings stride-2 du backbone
sont remplacés par `nn.PixelUnshuffle(2)` + conv 1x1 (4*C -> C_out) + BN + SiLU.

| modèle | stages remplacés |
|---|---|
| `MobileViTv4_XXS_pixunsh` | tous les stride-2 (mbv2 1, 4, 5, 6) |
| `MobileViTv4_XXS_pixunsh_late` | seulement mbv2 5 et 6 (16x16 -> 8x8) |
| `MobileViTv4_XXS_pixunsh_all` | tous les stride-2 + stem |

A noter : les MAdds sont comparables (voire un peu supérieurs au dw 7x7 stride 2 à ces largeurs) ;
l'intérêt est matériel (GEMM 1x1 dense, bien mieux supporté par TensorRT/edge que le depthwise
stride 2) -> juger surtout sur la **latence CPU/edge** et l'accuracy.

```bash
for SEED in 0 1 2; do
  for M in $(grep -v '^#' phase0/models_zoo_pixunsh.txt); do
    MODEL=$M DATA_SET=IMNETTE DATA_PATH=./data/imagenette SEED=$SEED phase0/train.sh
  done
done
MODELS_FILE=phase0/models_zoo_pixunsh.txt CSV=phase0/results/bench_pixunsh.csv phase0/run_bench.sh
CKPT_DIR=outputs MODELS_FILE=phase0/models_zoo_pixunsh.txt DATA_SET=IMNETTE DATA_PATH=./data/imagenette \
  CSV=phase0/results/bench_pixunsh_ckpt.csv phase0/run_bench.sh
``` Grain fin (portes attention vs FF dans chaque
bloc) en itération 2 également.


## 10. Phase C — ImageNet-1k (branche vibe/imagenet-a2cd14)

Layout attendu (ImageFolder standard) :
```
data/imagenet/train/<wnid>/*.JPEG
data/imagenet/val/<wnid>/*.JPEG     # val ILSVRC2012 décompressée par classe
```

Recette single-GPU DGX Spark : batch total 1024 (`BATCH=512 UPDATE_FREQ=2`), `LR=0.012`
(scaling linéaire depuis la recette Imagenette 6e-3 @ 512), 300 époques (~1250 steps/époque).
Passer `EPOCHS=100 WARMUP_EPOCHS=10` pour un premier classement rapide des variantes.

```bash
# 1) reproduction baselines + variantes (3 seeds)
for SEED in 0 1 2; do
  for M in MobileViTv4_XXS MobileViTv4_XS MobileViTv4_linear_XXS MobileViTv4_XXS_localdil2            MobileViTv4_XXS_nostage02 MobileViTv4_XXS_convonly; do
    MODEL=$M DATA_SET=IMNET DATA_PATH=./data/imagenet SEED=$SEED       BATCH=512 UPDATE_FREQ=2 LR=0.012 EPOCHS=300 phase0/train.sh
  done
done

# 2) carve (meilleur reglage Imagenette : gate_lr=0.3, lambda=0.002, gate_init=0.1)
for SEED in 0 1 2; do
  MODEL=MobileViTv4_XS_carve CARVE=true CARVE_LAMBDA=0.002 CARVE_GATE_LR=0.3 CARVE_GATE_INIT=0.1     DATA_SET=IMNET DATA_PATH=./data/imagenet SEED=$SEED     BATCH=512 UPDATE_FREQ=2 LR=0.012 EPOCHS=300     OUT=outputs/imagenet_xs_carve_gl0.3_l0.002_s${SEED} phase0/train.sh
done

# 3) eval + bench + agrégation
MODEL=MobileViTv4_XS OUT=outputs/imagenet_mobilevitv4_xs_s0 DATA_SET=IMNET DATA_PATH=./data/imagenet phase0/eval.sh
CKPT_DIR=outputs MODELS_FILE=phase0/models_zoo_imagenet.txt DATA_SET=IMNET DATA_PATH=./data/imagenet \
  CSV=phase0/results/bench_imagenet_ckpt.csv phase0/run_bench.sh
python phase0/aggregate.py --outputs_dir outputs --bench_csv phase0/results/bench_imagenet_ckpt.csv \
  --out phase0/results/summary_imagenet.md
```

Objectif : reproduire ~70.25 % (XXS) / ~74.54 % (XS) de l'article ECCV, puis montrer que
XS_carve atteint ~XS dense a ~0.40 G (bloc 8x8 sculpte) et se compare a la Table 4 (MobileViT v3,
EdgeNeXt, SwiftFormer, MobileNet). Le carve sur ImageNet donne aussi la pression reelle
(total_images = 300 x 1.28M, calcule automatiquement).

### Parallelisation sur ROMEO (cluster GH200, Slurm)

Un run par job (grille parallele, temps mur ~= 1 run) :
```bash
for M in $(grep -v '^#' phase0/models_zoo_imagenet.txt); do
  for SEED in 0 1 2; do
    MODEL=$M SEED=$SEED sbatch phase0/slurm_train.sh        # adapter --gres/partition dans le script
  done
done
# carve a part (env CARVE) :
for SEED in 0 1 2; do
  MODEL=MobileViTv4_XS_carve SEED=$SEED CARVE=true CARVE_LAMBDA=0.002 CARVE_GATE_LR=0.3 CARVE_GATE_INIT=0.1 \
    sbatch phase0/slurm_train.sh
done
```
`phase0/slurm_train.sh` fixe le batch total a 1024 et LR=0.012 quel que soit NPROC
(BATCH = 1024/(UPDATE_FREQ*NPROC)) : les runs restent comparables DGX vs ROMEO.
Astuce : `EPOCHS=100 WARMUP_EPOCHS=10` pour un premier classement rapide de toute la grille.

### Environnement pip sur ROMEO (GH200, CUDA >= 12.6)

GH200 = sm_90 : il faut une roue torch CUDA 12.x/13.x (pas la roue CPU). Sur un noeud de login :

```bash
nvidia-smi                                  # relever la version CUDA du cluster (ex. 12.8 -> cu128, 13.x -> cu130)
# si ROMEO fournit un env python/torch via modules, preferer :
#   module load python/3.12 pytorch/2.x-cu128   # adapter selon `module avail`
# sinon venv dans le clone (partage entre jobs Slurm, en lecture seule ensuite) :
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # cu128 si CUDA 12.8, cu130 si CUDA 13.x
pip install -r phase0/requirements.txt        # timm>=1.0.0, fvcore, einops, seaborn, ...
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Verifier impérativement `torch.cuda.is_available() == True` et le nom du GPU (GH200) avant de soumettre :
les jobs Slurm reutilisent ce venv (ne pas le recreer dans le job).

### Préparation des données ImageNet-1k

Si `data/imagenet` n'existe pas :
- soit ImageNet existe déjà ailleurs (FS partagé ECCV) : `ln -s /chemin/vers/imagenet data/imagenet` ;
- soit télécharger ILSVRC2012 (compte image-net.org) : `ILSVRC2012_img_train.tar`, `ILSVRC2012_img_val.tar`,
  `ILSVRC2012_devkit_t12.tar.gz` dans `./data/archives/`, puis :
  ```bash
  ARCHIVES=./data/archives DATA_DIR=./data bash phase0/prepare_imagenet.sh   # ~150 Go, quelques heures
  ```
  Vérifier ensuite : `ls data/imagenet/train | wc -l` = 1000 et `ls data/imagenet/val | wc -l` = 1000.
