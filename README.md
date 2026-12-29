<div align="center">


<h2>PixRestore: Unified Image Restoration via Pixel Diffusion Transformer</h2>

🚩 Accepted by AAAI2027

<a href='https://arxiv.org/pdf/2608.16793'><img src='https://img.shields.io/badge/Paper-Arxiv-red'></a> <a href='https://csslc.github.io/pixrestore-page/'><img src='https://img.shields.io/badge/Project page-blue'></a>


[Lingchen Sun](https://scholar.google.com/citations?hl=zh-CN&tzom=-480&user=ZCDjTn8AAAAJ)<sup>1,2</sup>
| [Rongyuan Wu](https://scholar.google.com/citations?user=A-U8zE8AAAAJ&hl=zh-CN)<sup>1,2</sup> | 
[Xiangtao Kong](https://scholar.google.com/citations?hl=zh-CN&user=lueNzSgAAAAJ&view_op=list_works&sortby=pubdate)<sup>1,2</sup> |
[Jixin Zhao](https://scholar.google.com/citations?user=0Z89rfUAAAAJ)<sup>1,2</sup> |
[Qiaosi Yi](https://scholar.google.com/citations?user=y5bqy0AAAAAJ&hl=zh-CN)<sup>1,2</sup> 

[Yujing Sun](https://scholar.google.com/citations?user=kj3VUSwAAAAJ&hl=en)<sup>1,2</sup> |
[Shuaizheng Liu](https://scholar.google.com/citations?user=wzdCc-QAAAAJ&hl=zh-CN)<sup>1,2</sup> |
[Zhengqiang Zhang](https://scholar.google.com/citations?user=UX26wSMAAAAJ&hl=en)<sup>1,2</sup> | 
[Lei Zhang](https://www4.comp.polyu.edu.hk/~cslzhang)<sup>1,2</sup>

<sup>1</sup>The Hong Kong Polytechnic University, <sup>2</sup>OPPO Research Institute
</div>


![PixRestore](figs/fig1-new.png)

## ⏰ Update
- **2026.12.15**: Stage-1 multi-step pretrained models (`PixRestore-S/B/L/XL`) are released on [HuggingFace](https://huggingface.co/VCLab-PolyU/PixRestore/tree/main/pixrestore_stage1_multistep_models).
- **2026.12.15**: High-resolution tiled inference code and the 600-image [Real-World Benchmark](https://huggingface.co/VCLab-PolyU/PixRestore) are released.
- **2026.11.30**: 🎉 PixRestore is accepted by **AAAI 2027**!
- **2026.8.17**: Code and models are released.

:star: If PixRestore is helpful to your images or projects, please help star this repo. Thanks! :hugs:

## 🌟 Overview Framework
![PixRestore](figs/framework.jpg)

**We formulate UIR as a conditional flow matching problem in pixel space.**

(1) A VAE-free pixel DiT learns the conditional flow directly on RGB pixels, avoiding the lossy compression of a latent autoencoder. 

(2) To capture both degradation and semantic cues, we use a vision encoder to extract multi-layer dense features from the LQ image, and use an adaptive layer router to predict per-layer weights $p_l$. These weights fuse the features into a single representation, which is injected into the DiT blocks by cross-attention. In addition, the predicted weights enable hierarchical visual supervision, detailed in Sec. 3.2 of the paper. 

(3) For efficient inference, we finetune a single-step generator from the multi-step model via DINO-based adversarial objectives.

## ⚙ Dependencies and Installation
```shell
## git clone this repository
git clone https://github.com/csslc/PixRestore.git
cd PixRestore


# create an environment
conda create -n PixRestore
python=3.10 -y
conda activate PixRestore
pip install --upgrade pip
pip install -r requirements.txt
```

## 🍭 Quick Inference
#### Step 1: Download the pretrained models
- **One-step models (Stage 2, recommended):** Download `pixrestore-{s,b,l,xl}` from [`obox`](https://sbox.myoas.com/l/Ba05f09268ea6081a)(pwd: PixRestore824), [HuggingFace](https://huggingface.co/VCLab-PolyU/PixRestore), or [BaiduNetdisk](https://pan.baidu.com/s/1OcIskV3JlHb320sWQOut7A?pwd=0825)(pwd: 0825).
- **Multi-step models (Stage 1):** Download `pixrestore-{s,b,l,xl}` from [HuggingFace (`pixrestore_stage1_multistep_models`)](https://huggingface.co/VCLab-PolyU/PixRestore/tree/main/pixrestore_stage1_multistep_models).


DINOv2 is downloaded from Meta's official torch hub on first use. For offline
machines, clone [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2)
and pass a local repository and/or checkpoint:

```
--dinov2-repository /path/to/dinov2 \
--dinov2-checkpoint /path/to/dinov2_vits14_pretrain.pth
```


The same fields can be set in `configs/train.yaml`.

#### Step 2: Running testing command
- **One-step inference (Stage 2):**
  ```bash
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  accelerate launch \
    --multi_gpu \
    --num_processes 8 \
    inference.py \
    --config configs/train.yaml \
    -c /path/to/checkpoint \
    -i /path/to/image_or_folder \
    -o outputs/restored \
    --test-mode center_crop \
    --infer-steps 1 \
    --cfg-scale 1.0 \
    --method pixrestore \
    --seed 0
  ```

- **Multi-step inference (Stage 1):**
  ```bash
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  accelerate launch \
    --multi_gpu \
    --num_processes 8 \
    inference.py \
    -c /path/to/pixrestore_stage1_multistep_models/pixrestore-s \
    -i /path/to/image_or_folder \
    -o outputs/restored_stage1 \
    --test-mode center_crop \
    --infer-steps 10 \
    --cfg-scale 1.0 \
    --method pixrestore_stage1 \
    --seed 0
  ```
  Each Stage-1 model folder (`pixrestore-s/b/l/xl`) already includes its matching `config.json` (`--config` can be omitted). You can adjust `--infer-steps` (e.g., `10` or `4`) and `--cfg-scale` (e.g., `1.0` or `2.0`).

For high-resolution images (e.g., 2K/4K), enable Gaussian-blended tiled inference by adding `--tile-size 512 --tile-overlap 128` (keeps the original resolution without cropping; `--tile-size 0` (default) disables tiling).

The "--input" argument can be set to an LQ image, an LQ image folder or a Json file in the following format.

```
{"type": degradation, "data": dataset_name, "lq": "/path/to/input.png", "gt": "/path/to/target.png"}.
```

## 📊 Real-World Benchmark
We release our curated 600-image **PixRestore Real-World Benchmark** (`512×512`, 100 images each for `deblur`, `dehaze`, `deraindrop`, `derainstreak`, `desnow`, and `lowlightenhancement`) on [HuggingFace](https://huggingface.co/VCLab-PolyU/PixRestore) ([PixRestore_RealWorld_Benchmark.zip](https://huggingface.co/VCLab-PolyU/PixRestore/blob/main/PixRestore_RealWorld_Benchmark.zip)). After unzipping, pass `PixRestore_RealWorld_Benchmark/real_testdata.json` directly to `-i` / `--input` in `inference.py`.

## 🚋 Train
#### Step1: Prepare training data
Prepare the JSON file in the following format. Different Json files can be provided. During training, each file is sampled with the same sampling ratio.

```
{"lq": "/path/to/input.png", "gt": "/path/to/target.png"}.
```

#### Step2: Train Model
```bash
NUM_PROCESSES=8 bash scripts/train.sh \
  --manifest data/source_a.jsonl data/source_b.jsonl \
  --test-lq-dir data/validation/lq \
  --test-gt-dir data/validation/gt \
  --output-dir outputs/experiment
```

For DINO-GAN finetuning, use the GAN config and an optional pretrained model:

```bash
CONFIG=configs/train_gan.yaml NUM_PROCESSES=8 bash scripts/train.sh \
  --manifest data/source_a.jsonl data/source_b.jsonl \
  --pretrained /path/to/checkpoint \
  --output-dir outputs/gan_experiment
```

Run both self-contained CPU checks before a full training job. They create
temporary paired images and do not download DINO weights:

```bash
bash scripts/verify_standard.sh
bash scripts/verify_gan.sh
```

### Citations

If our code helps your research or work, please consider citing our paper.
The following are BibTeX references:

```bibtex
@inproceedings{sun2027pixrestore,
  title={PixRestore: Unified Image Restoration via Pixel Diffusion Transformer},
  author={Sun, Lingchen and Wu, Rongyuan and Kong, Xiangtao and Zhao, Jixin and Yi, Qiaosi and Sun, Yujing and Liu, Shuaizheng and Zhang, Zhengqiang and Zhang, Lei},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year={2027}
}
```


### License
This project is released under the [Apache 2.0 license](LICENSE).

### Acknowledgement
This project is based on [VOSR](https://github.com/cswry/VOSR), [LightningDIT](https://github.com/hustvl/lightningdit), and [JiT](https://github.com/LTH14/JiT). Thanks for the awesome works. 

### Contact
If you have any questions, please contact: ling-chen.sun@connect.polyu.hk


<details>
<summary>statistics</summary>

![visitors](https://visitor-badge.laobi.icu/badge?page_id=csslc/PixRestore)
</details>
