"""Model-independent camera-latent patch occlusion (old analysis files are unchanged).

python latent_occlusion_analysis.py --config config_latent_occlusion.py
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 latent_occlusion_analysis.py

Positive delta_mse / psnr_drop means removing a region hurts reconstruction.
Scores describe model reliance under a particular replacement, not intrinsic
optical information. No normalization, thresholding or clipping is applied to
predictions. Encoder runs once per image batch; only decoder runs per mask.
"""
import argparse
import copy
import csv
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
from experiment import DISTILLATION_MODES
from latent_occlusion_diagnostics import Diagnostics, export_diagnostics

ROOT = Path(__file__).resolve().parent


def resolve_path(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def read_config(path):
    path = resolve_path(path).resolve()
    spec = importlib.util.spec_from_file_location(f"_occlusion_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load config: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reconstruction(output):
    return output[0] if isinstance(output, (tuple, list)) else output


def psnr(mse):
    return -10 * math.log10(mse) if mse > 0 else float("inf")


def psnr_drop(baseline, masked):
    if baseline == masked:
        return 0.0
    return psnr(baseline) - psnr(masked)


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(json_safe(value), indent=2, default=str,
                                        ensure_ascii=False, allow_nan=False), encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def strict_load(module, state, label):
    if not state and module.state_dict():
        raise ValueError(f"No {label} weights found in checkpoint.")
    try:
        module.load_state_dict(state, strict=True)
    except RuntimeError as error:
        raise RuntimeError(f"{label} checkpoint mismatch. Match the ORIGINAL architecture "
                            f"and optical_chain_mode; no weights were skipped.\n{error}") from error


def extract(state, prefixes):
    for prefix in prefixes:
        result = {key[len(prefix):]: value for key, value in state.items()
                    if key.startswith(prefix)}
        if result:
            return result
    return {}


def strip_ddp(state):
    if state is None:
        return {}
    return {key.removeprefix("module."): value for key, value in state.items()}


class ModelAdapter(torch.nn.Module):
    """All model-specific code lives here; occlusion only calls encode/decode."""
    def __init__(self, config, checkpoint, device, model_spec):
        super().__init__()
        from model.opticalSimulation import ONN
        kind = model_spec["model_type"]
        if kind not in ("baseline", "student", "teacher"):
            raise ValueError(f"Unknown model_type: {kind}")
        self.kind = kind
        optical = copy.deepcopy(config.ENCODER_CONFIG)
        chain_mode = model_spec.get("optical_chain_mode", "from_config")
        if chain_mode == "legacy":
            optical.pop("OPTICAL_CHAIN", None)
        elif chain_mode != "from_config":
            raise ValueError("optical_chain_mode must be from_config or legacy")
        self.optical_config = optical
        self.encoder = ONN(optical)
        key = "RESTORMER_CONFIG" if kind == "baseline" else "RESTORMER_261106_CONFIG"
        if kind == "teacher" and hasattr(config, "TEACHER_ONLY_CONFIG"):
            key = "TEACHER_ONLY_CONFIG"
        key = model_spec.get("decoder_config_key", key)
        if key == "RESTORMER_261106_CONFIG" and not hasattr(config, key) and hasattr(config, "TEACHER_CONFIG"):
            from model.model_factory import teacher_config
            settings = copy.deepcopy(teacher_config(config))
        else:
            settings = copy.deepcopy(getattr(config, key))
        self.teacher_use_energy = settings.get("teacher_use_energy", False)
        if kind == "teacher":
            settings.update(
                dim=settings.get("teacher_dim", 16),
                heads=settings.get("teacher_heads", [1, 2, 4, 8]),
                num_blocks=settings.get("teacher_num_blocks", [1, 2, 2, 2]),
                num_refinement_blocks=settings.get("teacher_num_refinement_blocks", 2),
                inp_channels=3,
            )
            self.output_projection = torch.nn.Conv2d(3, settings["out_channels"], 1)
        self.decoder_config = settings
        mode = getattr(config, "MODEL_CONFIG", {}).get("training_mode")
        if kind == "student" and mode in DISTILLATION_MODES and "decoder_module" not in model_spec:
            from model.model_factory import build_student
            self.decoder = build_student(config)
        else:
            module = importlib.import_module(model_spec.get("decoder_module", "model.RestormerOfficial"))
            self.decoder = getattr(module, model_spec.get("decoder_class", "Restormer"))(settings)
        self.latent_kind = "complex_sensor_field" if kind == "teacher" else "camera_energy"
        self.to(device)
        # Full training checkpoints contain Python/NumPy RNG state: trusted files only.
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state = strip_ddp(saved.get("model_state_dict", saved))
        encoder_state = saved.get("encoder_state_dict")
        if encoder_state is None:
            encoder_state = extract(state, ["encoder.", "moduleList.0."])
        strict_load(self.encoder, strip_ddp(encoder_state), "ONN")
        if kind == "teacher":
            decoder_state = saved.get("teacher_state_dict")
            if decoder_state is None:
                decoder_state = extract(state, ["teacher.", "decoder.teacher."])
            projection = saved.get("teacher_output_projection_state_dict")
            if projection is None:
                projection = extract(state, ["teacher_output_projection.",
                                                "decoder.teacher_output_projection."])
            strict_load(self.output_projection, strip_ddp(projection), "teacher output projection")
        elif kind == "student":
            decoder_state = saved.get("student_state_dict", saved.get("decoder_state_dict"))
            if decoder_state is None:
                decoder_state = extract(state, ["decoder.student."])
            decoder_state = strip_ddp(decoder_state)
            if any(k.startswith("student.") for k in decoder_state):
                decoder_state = extract(decoder_state, ["student."])
        else:
            decoder_state = saved.get("decoder_state_dict")
            if decoder_state is None:
                decoder_state = extract(state, ["decoder.", "moduleList.1."])
        strict_load(self.decoder, strip_ddp(decoder_state), kind + " decoder")
        self.requires_grad_(False)
        self.eval()

    def encode(self, images):
        energy = reconstruction(self.encoder(images))
        if self.kind != "teacher":
            return energy
        field = next((layer.last_field for layer in self.encoder.layers
                        if getattr(layer, "last_field", None) is not None), None)
        if field is None:
            raise RuntimeError("Teacher analysis requires SensorLayer.last_field.")
        return field

    def decode(self, latent):
        if self.kind == "teacher":
            phase = latent.angle()
            magnitude = latent.abs()
            if self.teacher_use_energy:
                magnitude = magnitude.square()
            latent = torch.cat([magnitude, phase.sin(), phase.cos()], dim=1)
            return self.output_projection(reconstruction(self.decoder(latent)))
        return reconstruction(self.decoder(latent))


def make_regions(height, width, rows, cols):
    if not 1 <= rows <= height or not 1 <= cols <= width:
        raise ValueError(f"Grid {rows}x{cols} exceeds latent size {height}x{width}")
    return [dict(region_id=r*cols+c, row=r, col=c, y0=r*height//rows,
                    y1=(r+1)*height//rows, x0=c*width//cols, x1=(c+1)*width//cols)
            for r in range(rows) for c in range(cols)]


def mask_regions(latent, regions, fill):
    """Return [regions,batch,channels,height,width], without changing latent."""
    result = latent.unsqueeze(0).expand(len(regions), *latent.shape).clone()
    for index, region in enumerate(regions):
        area = (..., slice(region["y0"], region["y1"]), slice(region["x0"], region["x1"]))
        if fill == "zero":
            replacement = 0
        elif fill == "patch_mean":
            replacement = latent[area].mean(dim=(-2, -1), keepdim=True)
        else:
            raise ValueError(f"Unknown fill mode: {fill}")
        result[index][area] = replacement
    return result


def analyze(adapter, loader, sample_ids, settings, device, visualize_ids=None, diagnostics=None):
    baseline_rows, region_rows, examples = [], [], {}
    offset = 0
    regions = None
    visualize = set(sample_ids[:settings["save_sample_count"]] if visualize_ids is None else visualize_ids)
    with torch.inference_mode():
        for images, _ in tqdm(loader, desc="Latent occlusion", disable=dist.is_initialized() and dist.get_rank()!=0):
            images = images.to(device)
            ids = sample_ids[offset:offset+len(images)]
            latent = adapter.encode(images)
            if latent.ndim != 4:
                raise ValueError("Adapter.encode must return a BCHW tensor.")
            if not torch.isfinite(latent).all():
                raise ValueError("Non-finite latent values; check the model/optical configuration.")
            current = make_regions(*latent.shape[-2:], settings["grid_rows"], settings["grid_cols"])
            if regions is not None and regions != current:
                raise ValueError("Latent spatial size changed between batches.")
            regions = current
            baseline = adapter.decode(latent)
            if baseline.shape != images.shape:
                raise ValueError(f"Reconstruction/GT mismatch: {baseline.shape} vs {images.shape}")
            if not torch.isfinite(baseline).all():
                raise ValueError("Non-finite baseline reconstruction.")
            baseline_mse = (baseline-images).square().flatten(1).mean(1).cpu().tolist()
            if diagnostics is not None:
                diagnostics.begin_batch(latent, ids)
            for i, sample_id in enumerate(ids):
                baseline_rows.append(dict(sample_index=sample_id, mse=baseline_mse[i], psnr=psnr(baseline_mse[i])))
                if sample_id in visualize:
                    examples[sample_id] = dict(gt=images[i].cpu(), baseline=baseline[i].cpu(),
                                                latent=latent[i].abs().mean(0).cpu(), fills={})
            for fill in settings["fill_modes"]:
                for start in range(0, len(regions), settings["patches_per_forward"]):
                    chunk = regions[start:start+settings["patches_per_forward"]]
                    masked = mask_regions(latent, chunk, fill)
                    prediction = adapter.decode(masked.flatten(0,1)).reshape(len(chunk), *baseline.shape)
                    if not torch.isfinite(prediction).all():
                        raise ValueError(f"Non-finite masked reconstruction: fill={fill}, region={start}")
                    errors = (prediction-images.unsqueeze(0)).square().flatten(2).mean(2).cpu().tolist()
                    for k, region in enumerate(chunk):
                        for i, sample_id in enumerate(ids):
                            delta = errors[k][i] - baseline_mse[i]
                            region_rows.append(dict(sample_index=sample_id, fill=fill,
                                region_id=region["region_id"], baseline_mse=baseline_mse[i],
                                masked_mse=errors[k][i], delta_mse=delta,
                                psnr_drop=psnr_drop(baseline_mse[i], errors[k][i])))
                            if sample_id in examples:
                                saved = examples[sample_id]["fills"].setdefault(fill, dict(scores=[], worst_delta=-float("inf")))
                                saved["scores"].append(delta)
                                if delta > saved["worst_delta"]:
                                    if "worst_region" in saved:
                                        saved.update(second_worst_delta=saved["worst_delta"],
                                                     second_worst_region=saved["worst_region"],
                                                     second_reconstruction=saved["reconstruction"])
                                    saved.update(worst_delta=delta, worst_region=region,
                                                    reconstruction=prediction[k,i].cpu())
                                elif "second_worst_region" not in saved or delta > saved["second_worst_delta"]:
                                    saved.update(second_worst_delta=delta, second_worst_region=region,
                                                 second_reconstruction=prediction[k,i].cpu())
                    if diagnostics is not None:
                        diagnostics.observe(chunk, prediction, baseline, images, ids, fill, examples)
                if diagnostics is not None:
                    diagnostics.finish_fill(adapter, latent, baseline, images, ids, regions, fill)
            offset += len(images)
    return baseline_rows, region_rows, examples, regions


def finite_mean(values):
    values = [v for v in values if math.isfinite(v)]
    return sum(values)/len(values) if values else float("nan")


def summarize(rows, regions):
    groups = {}
    for row in rows:
        groups.setdefault((row["fill"], row["region_id"]), []).append(row)
    result = []
    for (fill, region_id), values in sorted(groups.items()):
        deltas = np.array([v["delta_mse"] for v in values])
        std = float(deltas.std(ddof=1)) if len(values)>1 else 0.0
        region = regions[region_id]
        result.append(dict(fill=fill, **region,
            pixel_count=(region["y1"]-region["y0"])*(region["x1"]-region["x0"]),
            count=len(values), mean_delta_mse=float(deltas.mean()), std_delta_mse=std,
            sem_delta_mse=std/math.sqrt(len(values)),
            mean_psnr_drop=finite_mean([v["psnr_drop"] for v in values]),
            harmful_fraction=float((deltas>0).mean())))
    for fill in {r["fill"] for r in result}:
        ordered = sorted((r for r in result if r["fill"]==fill),
                            key=lambda r:(-r["mean_delta_mse"],r["region_id"]))
        for rank, row in enumerate(ordered,1):
            row["importance_rank"] = rank
    return result


def heatmap(axis, values, shape, title, bound=None):
    matrix = np.array(values).reshape(shape)
    bound = max(float(np.abs(matrix).max()) if bound is None else bound, 1e-12)
    image = axis.imshow(matrix, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-bound,vcenter=0,vmax=bound))
    axis.set_title(title)
    axis.set_xlabel("Latent patch column"); axis.set_ylabel("Latent patch row")
    return image


def export_model(folder, name, adapter, baseline, rows, examples, regions, settings):
    folder.mkdir(parents=True, exist_ok=True)
    baseline.sort(key=lambda r:r["sample_index"])
    rows.sort(key=lambda r:(r["fill"],r["sample_index"],r["region_id"]))
    write_csv(folder/"baseline.csv",baseline)
    write_csv(folder/"per_sample_region.csv",rows)
    summary = summarize(rows,regions)
    write_csv(folder/"region_ranking.csv",summary)
    base_mse = sum(r["mse"] for r in baseline)/len(baseline)
    write_json(folder/"summary.json",dict(name=name,latent_kind=adapter.latent_kind,
        count=len(baseline),baseline_mse=base_mse,baseline_psnr=psnr(base_mse),
        settings=settings,regions=summary,
        psnr_drop_note="Non-finite PSNR values are null in JSON; ranking uses mean delta MSE."))
    shape=(settings["grid_rows"],settings["grid_cols"])
    maps={}
    for fill in settings["fill_modes"]:
        scores=[r["mean_delta_mse"] for r in summary if r["fill"]==fill]
        maps[fill]=scores
        fig,axis=plt.subplots(figsize=(6,5))
        im=heatmap(axis,scores,shape,f"{name}: {fill}, mean delta MSE")
        fig.colorbar(im,ax=axis,label="Masked MSE - baseline MSE")
        fig.tight_layout();fig.savefig(folder/f"importance_{fill}.png",dpi=160);plt.close(fig)
    for sample_id,sample in sorted(examples.items()):
        for fill,saved in sample["fills"].items():
            fig,axes=plt.subplots(1,6,figsize=(21,3.5))
            axes[0].imshow(sample["gt"].squeeze(),cmap="gray",vmin=0,vmax=1);axes[0].set_title("GT")
            axes[1].imshow(sample["latent"],cmap="gray");axes[1].set_title(adapter.latent_kind)
            axes[2].imshow(sample["baseline"].squeeze(),cmap="gray",vmin=0,vmax=1);axes[2].set_title("Full latent reconstruction")
            im=heatmap(axes[3],saved["scores"],shape,"Delta MSE by region")
            fig.colorbar(im,ax=axes[3],fraction=.046)
            axes[4].imshow(saved["reconstruction"].squeeze(),cmap="gray",vmin=0,vmax=1)
            axes[4].set_title(f"Worst patch removed: #{saved['worst_region']['region_id']}")
            if "second_worst_region" in saved:
                axes[5].imshow(saved["second_reconstruction"].squeeze(),cmap="gray",vmin=0,vmax=1)
                axes[5].set_title(f"Second worst patch removed: #{saved['second_worst_region']['region_id']}")
                second=saved["second_worst_region"]
                axes[1].add_patch(plt.Rectangle((second['x0']-.5,second['y0']-.5),
                    second['x1']-second['x0'],second['y1']-second['y0'],fill=False,edgecolor='orange',linewidth=1.5))
                axes[1].set_title(f"{adapter.latent_kind}\nRed: worst / Orange: second")
            else:
                axes[5].set_title("Second worst: N/A (one region)")
            region=saved["worst_region"]
            axes[1].add_patch(plt.Rectangle((region['x0']-.5,region['y0']-.5),
                region['x1']-region['x0'],region['y1']-region['y0'],fill=False,edgecolor='red',linewidth=1.5))
            for axis in (axes[0],axes[1],axes[2],axes[4],axes[5]):axis.axis("off")
            fig.suptitle(f"{name} | sample {sample_id} | {fill} | positive = harmful to remove")
            fig.tight_layout();fig.savefig(folder/f"sample_{sample_id:06d}_{fill}.png",dpi=160);plt.close(fig)
    return dict(name=name,latent_kind=adapter.latent_kind,baseline_mse=base_mse,
                baseline_psnr=psnr(base_mse),maps=maps)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="config_latent_occlusion.py")
    args=parser.parse_args()
    study=read_config(args.config)
    settings=dict(study.ANALYSIS_CONFIG)
    specs=study.MODELS
    if not specs or len({s['name'] for s in specs})!=len(specs):
        raise ValueError("Provide at least one model, with unique names.")
    for spec in specs:
        if not spec['name'] or Path(spec['name']).name!=spec['name'] or spec['name'] in ('.','..'):
            raise ValueError("Model names must be plain folder names.")
    for key in ('batch_size','grid_rows','grid_cols','patches_per_forward'):
        if not isinstance(settings[key],int) or settings[key]<1:
            raise ValueError(f"{key} must be a positive integer")
    if settings['save_sample_count']<0 or not settings['fill_modes'] or len(set(settings['fill_modes']))!=len(settings['fill_modes']):
        raise ValueError("Use nonnegative save_sample_count and unique fill_modes.")
    if any(fill not in ('zero','patch_mean') for fill in settings['fill_modes']):
        raise ValueError("Supported fill modes: zero, patch_mean")
    world=int(os.environ.get('WORLD_SIZE','1'));rank=int(os.environ.get('RANK','0'))
    local_rank=int(os.environ.get('LOCAL_RANK','0'))
    if world>1 and not settings.get('distributed',False):
        raise ValueError("Enable distributed in ANALYSIS_CONFIG when using torchrun.")
    if settings['batch_size']%world:
        raise ValueError("Global batch_size must divide evenly by GPU/process count.")
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank);device=torch.device('cuda',local_rank)
    else:device=torch.device('cpu')
    initialized=False
    try:
        if world>1:
            dist.init_process_group(backend='nccl' if device.type=='cuda' else 'gloo');initialized=True
        configs=[read_config(s['config_path']) for s in specs]
        canonical=json.dumps(configs[0].DATASET_CONFIG,sort_keys=True,default=str)
        if any(json.dumps(c.DATASET_CONFIG,sort_keys=True,default=str)!=canonical for c in configs[1:]):
            raise ValueError("Models must share DATASET_CONFIG for a fair same-image comparison.")
        from dataset import get_dataloaders
        _,_,base_loader=get_dataloaders(configs[0].DATASET_CONFIG,settings['batch_size']//world,
                                        settings.get('num_workers',0),False)
        dataset=base_loader.dataset
        ids=settings.get('sample_indices')
        if ids is None:
            count=settings.get('sample_count')
            count=len(dataset) if count is None else min(int(count),len(dataset))
            ids=sorted(random.Random(settings['sample_seed']).sample(range(len(dataset)),count))
        if not ids or len(set(ids))!=len(ids) or any(not isinstance(i,int) or i<0 or i>=len(dataset) for i in ids):
            raise ValueError("Select nonempty, unique, valid test-set sample indices.")
        local_ids=ids[rank::world]
        # Validate/select pairs before constructing models; all ranks/models use
        # the same sample IDs and static pair list for comparable interventions.
        Diagnostics(settings, ids)
        loader=DataLoader(Subset(dataset,local_ids),batch_size=settings['batch_size']//world,
                            num_workers=settings.get('num_workers',0),shuffle=False)
        # Pick visualization IDs globally; each rank retains only its own examples.
        wanted=set(ids[:settings['save_sample_count']])
        output=resolve_path(settings['output_dir'])
        if rank==0:
            output.mkdir(parents=True,exist_ok=True)
            write_json(output/'protocol.json',dict(analysis=settings,models=specs,
                sample_indices=ids,dataset_config=configs[0].DATASET_CONFIG,
                scoring='delta_mse=masked_mse-baseline_mse; psnr_drop=baseline_psnr-masked_psnr',
                note='Teacher masks complex field; energy models mask intensity. Modalities differ.'))
            print(f"[OCCLUSION] {len(ids)} samples, {settings['grid_rows']}x{settings['grid_cols']} patches; "
                    f"global batch={settings['batch_size']}, per-process={settings['batch_size']//world}")
        comparisons=[]
        for spec,config in zip(specs,configs):
            path=spec.get('checkpoint')
            if path is None:
                path=Path(config.TESTING_CONFIG['weight_save_dir'])/config.TESTING_CONFIG['weight_save_name']
            checkpoint=resolve_path(path)
            if not checkpoint.is_file():raise FileNotFoundError(checkpoint)
            if rank==0:print(f"[MODEL] {spec['name']}: {checkpoint}")
            if spec.get('adapter_factory'):
                module,factory=spec['adapter_factory'].split(':')
                adapter=getattr(importlib.import_module(module),factory)(config,checkpoint,device,spec)
            else:adapter=ModelAdapter(config,checkpoint,device,spec)
            diagnostics=Diagnostics(settings, ids)
            if rank==0 and diagnostics.pairs:
                print(f"[PAIRWISE] {len(diagnostics.pair_ids)} fixed images, {len(diagnostics.pairs)} fixed pairs per fill")
            baseline,rows,examples,regions=analyze(adapter,loader,local_ids,settings,device,wanted,diagnostics)
            payload=(baseline,rows,examples,regions,diagnostics.payload())
            if world>1:
                gathered=[None]*world if rank==0 else None
                dist.gather_object(payload,gathered,dst=0)
            else:gathered=[payload]
            if rank==0:
                baseline=[];rows=[];examples={};regions=None
                diagnostic_payloads=[]
                for b,r,e,layout,d in gathered:
                    baseline.extend(b);rows.extend(r);examples.update(e)
                    diagnostic_payloads.append(d)
                    if layout is not None:
                        if regions is not None and regions!=layout:raise ValueError('Different latent grids across ranks')
                        regions=layout
                if sorted(r['sample_index'] for r in baseline)!=sorted(ids):
                    raise RuntimeError('Missing/duplicate distributed samples')
                if len(rows)!=len(ids)*len(regions)*len(settings['fill_modes']):
                    raise RuntimeError('Missing/duplicate region results')
                folder=output/spec['name']
                comparisons.append(export_model(folder,spec['name'],adapter,baseline,rows,examples,regions,settings))
                export_diagnostics(folder,spec['name'],adapter.latent_kind,regions,settings,
                                   diagnostic_payloads,examples,write_csv,write_json)
                write_json(folder/'model_config.json',dict(spec=spec,checkpoint=str(checkpoint.resolve()),
                    encoder=getattr(adapter,'optical_config',config.ENCODER_CONFIG),
                    decoder=getattr(adapter,'decoder_config',None),
                    teacher_use_energy=getattr(adapter,'teacher_use_energy',None)))
                print(f"[SAVED] {folder}")
            if world>1:dist.barrier()
            del adapter,payload,gathered,baseline,rows,examples,diagnostics
            if rank==0:del diagnostic_payloads
            if device.type=='cuda':torch.cuda.empty_cache()
        if rank==0:
            write_json(output/'comparison.json',comparisons)
            write_csv(output/'comparison.csv',[{k:v for k,v in row.items() if k!='maps'} for row in comparisons])
            for fill in settings['fill_modes']:
                bound=max(abs(v) for row in comparisons for v in row['maps'][fill])
                fig,axes=plt.subplots(1,len(comparisons),squeeze=False,figsize=(6*len(comparisons),5))
                for axis,row in zip(axes[0],comparisons):
                    im=heatmap(axis,row['maps'][fill],(settings['grid_rows'],settings['grid_cols']),row['name'],bound)
                    fig.colorbar(im,ax=axis,label='Mean delta MSE')
                fig.suptitle(f'{fill}: shared color scale; modalities are reported in comparison.csv')
                fig.tight_layout();fig.savefig(output/f'comparison_{fill}.png',dpi=160);plt.close(fig)
    finally:
        if initialized:dist.destroy_process_group()


if __name__=='__main__':
    main()
