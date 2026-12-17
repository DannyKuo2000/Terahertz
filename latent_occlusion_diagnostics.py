"""Streaming patch-to-output maps and conditional pairwise occlusion diagnostics.

Four reconstructions use the same image and the same independently computed
patch replacement values. No clipping is used in any metric. Positive MSE
interaction alone does not establish decoder nonlinearity or information synergy.
"""
from itertools import combinations
import csv
import math
from pathlib import Path
import random

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import torch


def choose_pairs(settings, region_count):
    explicit = settings.get("pairwise_pairs")
    if explicit is not None:
        result = []
        for pair in explicit:
            if len(pair) != 2 or any(not isinstance(v, int) or not 0 <= v < region_count for v in pair):
                raise ValueError("pairwise_pairs must contain two valid integer patch IDs per pair.")
            pair = tuple(sorted(pair))
            if pair[0] == pair[1] or pair in result:
                raise ValueError("Use distinct patches and unique unordered pairs.")
            result.append(pair)
        return result
    count = settings.get("pairwise_pair_count", 16)
    if not isinstance(count, int) or count < 0:
        raise ValueError("pairwise_pair_count must be a nonnegative integer.")
    rng = random.Random(settings.get("pairwise_seed", 1234))
    cols = settings["grid_cols"]
    neighbors, distant = [], []
    for a, b in combinations(range(region_count), 2):
        distance = abs(a//cols-b//cols) + abs(a%cols-b%cols)
        (neighbors if distance == 1 else distant).append((a, b))
    near = rng.sample(neighbors, min((count+1)//2, len(neighbors)))
    far = rng.sample(distant, min(count-len(near), len(distant)))
    remaining = count-len(near)-len(far)
    if remaining:
        unused = [p for p in neighbors+distant if p not in near and p not in far]
        near += rng.sample(unused, min(remaining, len(unused)))
    return near+far


def mask_pairs(latent, pairs, regions, fill):
    result = latent.unsqueeze(0).expand(len(pairs), *latent.shape).clone()
    for k, pair in enumerate(pairs):
        for region_id in pair:
            region = regions[region_id]
            area = (..., slice(region["y0"], region["y1"]), slice(region["x0"], region["x1"]))
            # Always use the ORIGINAL patch mean, not the union's mean or a
            # value calculated after masking the other patch.
            replacement = 0 if fill == "zero" else latent[area].mean((-2, -1), keepdim=True)
            result[k][area] = replacement
    return result


def pair_metrics(full, only_a, only_b, joint, target):
    """BCHW inputs; one scalar per image for each reported metric."""
    expected = only_a+only_b-full
    mse = lambda image: (image-target).square().flatten(1).mean(1)
    l0, la, lb, lab, le = map(mse, (full, only_a, only_b, joint, expected))
    cross = 2*((only_a-full)*(only_b-full)).flatten(1).mean(1)
    return dict(baseline_mse=l0, a_mse=la, b_mse=lb, joint_mse=lab,
                a_delta_mse=la-l0, b_delta_mse=lb-l0,
                single_delta_sum=la+lb-2*l0, joint_delta_mse=lab-l0,
                mse_interaction=lab-la-lb+l0, additive_prediction_mse=le,
                excess_mse_vs_additive=lab-le,
                output_nonadditivity_mse=(joint-expected).square().flatten(1).mean(1),
                mse_cross_term=cross)


def footprint(abs_change, squared_change, relative, absolute):
    """Inputs [...,H,W]; return footprint measures with leading dimensions intact."""
    height, width = abs_change.shape[-2:]
    threshold = torch.maximum(abs_change.amax((-2, -1))*relative,
                              abs_change.new_tensor(absolute))
    support = abs_change > threshold[..., None, None]
    y = torch.arange(height, device=abs_change.device, dtype=abs_change.dtype)[:, None]
    x = torch.arange(width, device=abs_change.device, dtype=abs_change.dtype)[None, :]
    y0 = torch.where(support, y, height).amin((-2, -1))
    y1 = torch.where(support, y+1, 0).amax((-2, -1))
    x0 = torch.where(support, x, width).amin((-2, -1))
    x1 = torch.where(support, x+1, 0).amax((-2, -1))
    weight = squared_change.sum((-2, -1)).clamp_min(1e-30)
    cy = (squared_change*y).sum((-2, -1))/weight
    cx = (squared_change*x).sum((-2, -1))/weight
    radius = ((squared_change*((y-cy[..., None, None]).square() +
                              (x-cx[..., None, None]).square())).sum((-2, -1))/weight).sqrt()
    return dict(mean_abs_change=abs_change.mean((-2, -1)),
                output_change_mse=squared_change.mean((-2, -1)),
                affected_pixel_fraction=support.float().mean((-2, -1)),
                affected_bbox_fraction=(y1-y0).clamp_min(0)*(x1-x0).clamp_min(0)/(height*width),
                rms_radius_pixels=radius)


class Diagnostics:
    def __init__(self, settings, sample_ids):
        self.settings = settings
        self.influence_enabled = settings.get("patch_to_output_enabled", False)
        count = settings["grid_rows"]*settings["grid_cols"]
        regions = settings.get("influence_region_ids")
        self.selected_regions = set(range(count) if regions is None else regions)
        if any(not isinstance(v, int) or not 0 <= v < count for v in self.selected_regions):
            raise ValueError("Invalid influence_region_ids.")
        self.relative = float(settings.get("influence_relative_threshold", .1))
        self.absolute = float(settings.get("influence_absolute_threshold", 1e-6))
        if not math.isfinite(self.relative) or not 0 <= self.relative <= 1 or not math.isfinite(self.absolute) or self.absolute < 0:
            raise ValueError("Use a relative threshold in [0,1] and a finite nonnegative absolute threshold.")
        tolerance = float(settings.get("interaction_zero_tolerance", 1e-10))
        if not math.isfinite(tolerance) or tolerance < 0:
            raise ValueError("interaction_zero_tolerance must be finite and nonnegative.")
        for key in ("pairwise_save_sample_count", "pairwise_save_pair_count"):
            if not isinstance(settings.get(key, 0), int) or settings.get(key, 0) < 0:
                raise ValueError(f"{key} must be a nonnegative integer.")
        self.pairs = choose_pairs(settings, count) if settings.get("pairwise_enabled", False) else []
        pair_count = settings.get("pairwise_sample_count", 32)
        if pair_count is not None and (not isinstance(pair_count, int) or pair_count < 1):
            raise ValueError("pairwise_sample_count must be positive or None.")
        rng = random.Random(settings.get("pairwise_seed", 1234))
        chosen = sample_ids if pair_count is None else sorted(rng.sample(sample_ids, min(pair_count, len(sample_ids))))
        self.pair_ids = set(chosen) if self.pairs else set()
        self.pair_visual_ids = set(chosen[:settings.get("pairwise_save_sample_count", 4)])
        self.endpoints = {v for pair in self.pairs for v in pair}
        self.influence = {}
        self.pair_rows = []
        self.pair_examples = []
        self.latent_sum = None
        self.latent_count = 0
        self.single_cache = {}

    def begin_batch(self, latent, ids):
        self.pair_positions = [i for i, sample_id in enumerate(ids) if sample_id in self.pair_ids]
        self.single_cache = {}
        if self.influence_enabled:
            total = latent.abs().mean(1).sum(0).double().cpu().numpy()
            self.latent_sum = total if self.latent_sum is None else self.latent_sum+total
            self.latent_count += len(ids)

    def observe(self, chunk, prediction, baseline, images, ids, fill, examples):
        if self.pair_positions:
            for k, region in enumerate(chunk):
                if region["region_id"] in self.endpoints:
                    self.single_cache[region["region_id"]] = prediction[k, self.pair_positions].cpu()
        if not self.influence_enabled:
            return
        difference = prediction-baseline.unsqueeze(0)
        absolute = difference.abs().mean(2)
        squared = difference.square().mean(2)
        error_delta = ((prediction-images.unsqueeze(0)).square() -
                       (baseline-images).square().unsqueeze(0)).mean(2)
        metrics = {key: value.cpu().numpy() for key, value in
                   footprint(absolute, squared, self.relative, self.absolute).items()}
        abs_sum = absolute.sum(1).double().cpu().numpy()
        error_sum = error_delta.sum(1).double().cpu().numpy()
        for k, region in enumerate(chunk):
            region_id = region["region_id"]
            if region_id not in self.selected_regions:
                continue
            key = (fill, region_id)
            if key not in self.influence:
                self.influence[key] = dict(count=0, abs_sum=np.zeros_like(abs_sum[k]),
                                          error_sum=np.zeros_like(error_sum[k]), metrics={})
            item = self.influence[key]
            item["count"] += len(ids)
            item["abs_sum"] += abs_sum[k]
            item["error_sum"] += error_sum[k]
            for metric, values in metrics.items():
                item["metrics"][metric] = item["metrics"].get(metric, 0.) + float(values[k].sum(dtype=np.float64))
        # Keep only the current top two maps per visualized image, not every
        # output image for every patch in the full test set.
        for i, sample_id in enumerate(ids):
            if sample_id not in examples:
                continue
            saved = examples[sample_id]["fills"][fill]
            wanted = {saved["worst_region"]["region_id"]}
            if "second_worst_region" in saved:
                wanted.add(saved["second_worst_region"]["region_id"])
            cache = saved.setdefault("influence_maps", {})
            for region_id in list(cache):
                if region_id not in wanted:
                    del cache[region_id]
            for k, region in enumerate(chunk):
                region_id = region["region_id"]
                if region_id in wanted and region_id in self.selected_regions:
                    cache[region_id] = dict(absolute=absolute[k,i].cpu(), error_delta=error_delta[k,i].cpu())

    def finish_fill(self, adapter, latent, baseline, images, ids, regions, fill):
        if not self.pair_positions:
            self.single_cache = {}
            return
        selected = self.pair_positions
        latent, baseline, images = latent[selected], baseline[selected], images[selected]
        sample_ids = [ids[i] for i in selected]
        chunk_size = self.settings["patches_per_forward"]
        for start in range(0, len(self.pairs), chunk_size):
            pairs = self.pairs[start:start+chunk_size]
            masked = mask_pairs(latent, pairs, regions, fill)
            joint = adapter.decode(masked.flatten(0,1)).reshape(len(pairs), *baseline.shape)
            if not torch.isfinite(joint).all():
                raise ValueError("Non-finite jointly masked reconstruction.")
            for k, (a, b) in enumerate(pairs):
                only_a = self.single_cache[a].to(baseline.device)
                only_b = self.single_cache[b].to(baseline.device)
                metrics = {name: value.cpu().tolist() for name, value in
                           pair_metrics(baseline, only_a, only_b, joint[k], images).items()}
                for i, sample_id in enumerate(sample_ids):
                    self.pair_rows.append(dict(sample_index=sample_id, fill=fill, patch_a=a, patch_b=b,
                                               **{name: value[i] for name, value in metrics.items()}))
                    if sample_id in self.pair_visual_ids and start+k < self.settings.get("pairwise_save_pair_count", 2):
                        self.pair_examples.append(dict(sample_index=sample_id, fill=fill, patch_a=a, patch_b=b,
                            gt=images[i].cpu(), full=baseline[i].cpu(), a=only_a[i].cpu(), b=only_b[i].cpu(),
                            joint=joint[k,i].cpu(), latent=latent[i].abs().mean(0).cpu(),
                            metrics={name: value[i] for name, value in metrics.items()}))
        self.single_cache = {}

    def payload(self):
        return dict(influence=self.influence, latent_sum=self.latent_sum, latent_count=self.latent_count,
                    pair_rows=self.pair_rows, pair_examples=self.pair_examples,
                    pairs=self.pairs, pair_sample_ids=sorted(self.pair_ids))


def merge_payloads(payloads):
    result = dict(influence={}, latent_sum=None, latent_count=0, pair_rows=[], pair_examples=[])
    for payload in payloads:
        result["pair_rows"].extend(payload["pair_rows"])
        result["pair_examples"].extend(payload["pair_examples"])
        result["latent_count"] += payload["latent_count"]
        if payload["latent_sum"] is not None:
            result["latent_sum"] = (payload["latent_sum"].copy() if result["latent_sum"] is None
                                     else result["latent_sum"]+payload["latent_sum"])
        for key, entry in payload["influence"].items():
            if key not in result["influence"]:
                result["influence"][key] = dict(count=0, abs_sum=np.zeros_like(entry["abs_sum"]),
                                               error_sum=np.zeros_like(entry["error_sum"]), metrics={})
            target = result["influence"][key]
            target["count"] += entry["count"]
            target["abs_sum"] += entry["abs_sum"]
            target["error_sum"] += entry["error_sum"]
            for metric, value in entry["metrics"].items():
                target["metrics"][metric] = target["metrics"].get(metric, 0.)+value
    result["pair_rows"].sort(key=lambda r:(r["fill"],r["patch_a"],r["patch_b"],r["sample_index"]))
    return result


def signed_image(axis, image, title):
    values = np.asarray(image)
    bound = max(float(np.abs(values).max()), 1e-12)
    artist = axis.imshow(values, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-bound,vcenter=0,vmax=bound))
    axis.set_title(title)
    plt.colorbar(artist, ax=axis, fraction=.046)


def mark_region(axis, region, color):
    axis.add_patch(plt.Rectangle((region['x0']-.5, region['y0']-.5),
                   region['x1']-region['x0'], region['y1']-region['y0'],
                   fill=False, edgecolor=color, linewidth=1.5))


def export_pairwise_totals(root, name, fill, matrix):
    """Sum the saved mean interaction matrix by patch; omit missing/self pairs."""
    root = Path(root)/"patch_totals"
    root.mkdir(parents=True, exist_ok=True)
    valid = np.isfinite(matrix)
    valid = valid.copy()
    np.fill_diagonal(valid, False)
    values = np.where(valid, matrix, 0.)
    counts = valid.sum(axis=1)
    signed = values.sum(axis=1)
    absolute = np.abs(values).sum(axis=1)
    # A patch with no observations is missing, not a measured zero.
    signed[counts == 0] = np.nan
    absolute[counts == 0] = np.nan
    with (root/f"patch_totals_{fill}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["patch_id", "tested_partner_count", "signed_sum", "absolute_sum"])
        for patch_id in range(len(matrix)):
            writer.writerow([patch_id, int(counts[patch_id]),
                             signed[patch_id] if counts[patch_id] else "",
                             absolute[patch_id] if counts[patch_id] else ""])
    for key, totals, title in (
        ("signed_sum", signed, "Signed sum of pairwise interactions"),
        ("absolute_sum", absolute, "Sum of absolute pairwise interactions"),
    ):
        fig, axis = plt.subplots(figsize=(16, 5))
        positions = np.arange(len(matrix))
        colors = np.where(totals < 0, "#2878b5", "#c74545") if key == "signed_sum" else "#2878b5"
        axis.bar(positions, totals, color=colors, width=.8)
        axis.axhline(0, color="black", linewidth=.7)
        axis.set_xticks(positions, labels=positions, rotation=90, fontsize=7)
        axis.set_xlim(-1, len(matrix))
        axis.set_xlabel("Latent patch ID (row-major)")
        axis.set_ylabel("Sum of mean excess MSE" if key == "signed_sum" else "Sum of |mean excess MSE|")
        axis.set_title(f"{name}: {fill}\n{title}")
        fig.text(.5, .015, "Diagonal and untested pairs excluded; no observations = no bar. Counts are saved in CSV.",
                 ha="center", fontsize=9)
        fig.tight_layout(rect=(0, .035, 1, 1))
        fig.savefig(root/f"{key}_{fill}.png", dpi=180)
        plt.close(fig)
    return signed, absolute, counts


def export_pairwise_matrix(root, name, fill, summary, region_count):
    """Symmetric patch-pair means; NaN denotes untested pairs and the diagonal."""
    matrix = np.full((region_count, region_count), np.nan, dtype=np.float64)
    counts = np.zeros((region_count, region_count), dtype=np.int64)
    for row in summary:
        a, b = row["patch_a"], row["patch_b"]
        matrix[a, b] = matrix[b, a] = row["mean_excess_mse_vs_additive"]
        counts[a, b] = counts[b, a] = row["count"]
    np.savez_compressed(root/f"joint_mse_vs_additive_matrix_{fill}.npz",
                        patch_ids=np.arange(region_count),
                        mean_excess_mse_vs_additive=matrix, sample_counts=counts)
    valid = matrix[np.isfinite(matrix)]
    bound = max(float(np.abs(valid).max()) if valid.size else 0., 1e-12)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#dddddd")
    fig, axis = plt.subplots(figsize=(10, 9))
    artist = axis.imshow(np.ma.masked_invalid(matrix), cmap=cmap,
                         norm=TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound),
                         interpolation="nearest", aspect="equal")
    ticks = sorted(set(range(0, region_count, max(1, math.ceil(region_count/20)))) |
                   {region_count-1})
    axis.set_xticks(ticks)
    axis.set_yticks(ticks)
    axis.set_xlabel("Patch B ID (row-major)")
    axis.set_ylabel("Patch A ID (row-major)")
    axis.set_title(f"{name}: {fill}\nJoint MSE vs additive prediction")
    fig.colorbar(artist, ax=axis, label="Mean [MSE(joint, GT) - MSE(additive prediction, GT)]")
    fig.text(.5, .015, "Red: joint MSE higher | Blue: joint MSE lower | Gray: untested / diagonal",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .035, 1, 1))
    fig.savefig(root/f"joint_mse_vs_additive_matrix_{fill}.png", dpi=180)
    plt.close(fig)
    export_pairwise_totals(root, name, fill, matrix)
    return matrix, counts


def export_diagnostics(folder, name, latent_kind, regions, settings, payloads, examples,
                       write_csv, write_json):
    data = merge_payloads(payloads)
    if data["influence"]:
        root = folder/"patch_to_output"
        root.mkdir(exist_ok=True)
        footprint_rows, matrix_rows = [], []
        mean_latent = data["latent_sum"]/data["latent_count"]
        fills = sorted({key[0] for key in data["influence"]})
        for fill in fills:
            entries = sorted((region_id, item) for (f, region_id), item in data["influence"].items() if f==fill)
            abs_maps, error_maps, patch_ids = [], [], []
            for region_id, item in entries:
                absolute = item["abs_sum"]/item["count"]
                error_delta = item["error_sum"]/item["count"]
                abs_maps.append(absolute); error_maps.append(error_delta); patch_ids.append(region_id)
                footprint_rows.append(dict(fill=fill, region_id=region_id, count=item["count"],
                    **{metric: value/item["count"] for metric, value in item["metrics"].items()}))
                if settings.get("influence_save_region_maps", True):
                    fig, axes = plt.subplots(1,3,figsize=(13,4))
                    axes[0].imshow(mean_latent,cmap="gray");axes[0].set_title(f"Mean {latent_kind}: patch #{region_id}")
                    mark_region(axes[0],regions[region_id],"red")
                    artist=axes[1].imshow(absolute,cmap="magma",vmin=0)
                    axes[1].set_title("Mean absolute output change");fig.colorbar(artist,ax=axes[1],fraction=.046)
                    signed_image(axes[2],error_delta,"Mean pixel MSE change (+ worse)")
                    for axis in axes:axis.axis("off")
                    fig.suptitle(f"{name} | {fill} | latent patch #{region_id}")
                    fig.tight_layout();fig.savefig(root/f"patch_{region_id:04d}_{fill}.png",dpi=150);plt.close(fig)
            np.savez_compressed(root/f"maps_{fill}.npz",region_ids=patch_ids,
                                mean_abs_output_change=np.stack(abs_maps),mean_pixel_mse_change=np.stack(error_maps))
            height,width=abs_maps[0].shape
            out_rows,out_cols=min(settings["grid_rows"],height),min(settings["grid_cols"],width)
            matrix=[]
            for region_id,image in zip(patch_ids,abs_maps):
                values=[]
                for row in range(out_rows):
                    for col in range(out_cols):
                        value=float(image[row*height//out_rows:(row+1)*height//out_rows,
                                          col*width//out_cols:(col+1)*width//out_cols].mean())
                        values.append(value)
                        matrix_rows.append(dict(fill=fill,latent_region_id=region_id,
                            output_region_id=row*out_cols+col,mean_abs_output_change=value))
                matrix.append(values)
            fig,axis=plt.subplots(figsize=(9,7))
            artist=axis.imshow(matrix,cmap="magma",aspect="auto",vmin=0)
            axis.set_xlabel("Output region ID (row-major)");axis.set_ylabel("Latent region ID")
            ticks=list(range(0,len(patch_ids),max(1,math.ceil(len(patch_ids)/20))))
            axis.set_yticks(ticks,[patch_ids[i] for i in ticks])
            axis.set_title(f"{name}: {fill} patch-to-output influence")
            fig.colorbar(artist,ax=axis,label="Mean absolute output change")
            fig.tight_layout();fig.savefig(root/f"influence_matrix_{fill}.png",dpi=160);plt.close(fig)
        write_csv(root/"footprint_summary.csv",footprint_rows)
        write_csv(root/"influence_matrix.csv",matrix_rows)
        write_json(root/"definitions.json",dict(
            affected_pixels="mean-channel abs(output_masked-output_full) > max(absolute_threshold, relative_threshold*per-image peak)",
            relative_threshold=settings.get("influence_relative_threshold",.1),
            absolute_threshold=settings.get("influence_absolute_threshold",1e-6),
            bbox="Axis-aligned bounding box of affected pixels; includes gaps.",
            radius="RMS distance from output-change centroid, weighted by squared output change, in output pixels.",
            mean_pixel_mse_change="MSE(masked, GT) - MSE(full, GT), per output pixel.",
            averaging="Footprint statistics are computed per image then averaged; maps are dataset averages."))
        for sample_id,sample in sorted(examples.items()):
            for fill,saved in sample["fills"].items():
                for region_id,maps in saved.get("influence_maps",{}).items():
                    recon = saved["reconstruction"] if region_id==saved["worst_region"]["region_id"] else saved["second_reconstruction"]
                    absolute=maps["absolute"].numpy()
                    support=absolute>max(settings.get("influence_absolute_threshold",1e-6),
                                         settings.get("influence_relative_threshold",.1)*float(absolute.max()))
                    fig,axes=plt.subplots(2,4,figsize=(16,8))
                    for axis,image,title in zip(axes[0],[sample["gt"],sample["latent"],sample["baseline"],recon],
                                               ["GT",f"{latent_kind}: patch #{region_id}","Full latent","Patch removed"]):
                        axis.imshow(image.squeeze(),cmap="gray",**({} if axis is axes[0,1] else dict(vmin=0,vmax=1)))
                        axis.set_title(title)
                    mark_region(axes[0,1],regions[region_id],"red")
                    artist=axes[1,0].imshow(absolute,cmap="magma",vmin=0)
                    axes[1,0].set_title("Absolute output change");fig.colorbar(artist,ax=axes[1,0],fraction=.046)
                    signed_image(axes[1,1],maps["error_delta"],"Pixel MSE change (+ worse)")
                    axes[1,2].imshow(support,cmap="gray",vmin=0,vmax=1)
                    axes[1,2].set_title(f"Affected pixels: {support.mean():.1%}")
                    axes[1,3].text(.05,.5,
                        f"Mean delta MSE: {float(maps['error_delta'].mean()):.6g}\n"
                        f"Mean absolute change: {absolute.mean():.6g}\n"
                        f"Affected pixel fraction: {support.mean():.1%}\n\n"
                        f"Threshold: max({settings.get('influence_absolute_threshold',1e-6):g},\n"
                        f"{settings.get('influence_relative_threshold',.1):g} x per-image peak)",
                        transform=axes[1,3].transAxes,va="center",fontsize=11)
                    for axis in axes.flat:axis.axis("off")
                    fig.suptitle(f"{name} | sample {sample_id} | patch #{region_id} | {fill}")
                    fig.tight_layout();fig.savefig(root/f"sample_{sample_id:06d}_patch_{region_id:04d}_{fill}.png",dpi=150);plt.close(fig)
    if data["pair_rows"]:
        root=folder/"pairwise_interaction"
        root.mkdir(exist_ok=True)
        write_csv(root/"per_sample_pairs.csv",data["pair_rows"])
        grouped={}
        for row in data["pair_rows"]:
            grouped.setdefault((row["fill"],row["patch_a"],row["patch_b"]),[]).append(row)
        expected_count=len(payloads[0]["pair_sample_ids"])*len(payloads[0]["pairs"])*len(settings["fill_modes"])
        keys={(row["sample_index"],row["fill"],row["patch_a"],row["patch_b"]) for row in data["pair_rows"]}
        if len(keys)!=len(data["pair_rows"]) or len(keys)!=expected_count:
            raise RuntimeError("Missing or duplicate distributed pairwise results.")
        summary=[]
        metrics=[key for key in data["pair_rows"][0] if key not in ("sample_index","fill","patch_a","patch_b")]
        for (fill,a,b),rows in sorted(grouped.items()):
            item=dict(fill=fill,patch_a=a,patch_b=b,count=len(rows))
            for metric in metrics:
                values=np.array([row[metric] for row in rows])
                item["mean_"+metric]=float(values.mean())
                if metric in ("mse_interaction","excess_mse_vs_additive","output_nonadditivity_mse"):
                    item["std_"+metric]=float(values.std(ddof=1)) if len(values)>1 else 0.
                    item["sem_"+metric]=item["std_"+metric]/math.sqrt(len(values))
                    tolerance=settings.get("interaction_zero_tolerance",1e-10)
                    item["positive_fraction_"+metric]=float((values>tolerance).mean())
                    item["negative_fraction_"+metric]=float((values < -tolerance).mean())
                    item["near_zero_fraction_"+metric]=float((np.abs(values)<=tolerance).mean())
            summary.append(item)
        write_csv(root/"pair_summary.csv",summary)
        write_json(root/"definitions.json",dict(pairs=payloads[0]["pairs"],sample_indices=payloads[0]["pair_sample_ids"],
            mse_interaction="L_AB - L_A - L_B + L_0; includes quadratic-loss cross terms.",
            additive_prediction="output_A + output_B - output_full (unclipped)",
            excess_mse_vs_additive="MSE(actual joint output,GT) - MSE(additive prediction,GT)",
            pairwise_matrix="Symmetric patch-ID matrix of mean excess_mse_vs_additive across selected images; NaN/gray = untested or diagonal. Mirrored cells represent the same unordered pair, not extra measurements.",
            output_nonadditivity_mse="mean((actual joint output - additive prediction)^2)",
            mse_cross_term="2*mean((output_A-output_full)*(output_B-output_full))",
            sign_zero_tolerance=settings.get("interaction_zero_tolerance",1e-10),
            caution="Conditional on the unmasked background and fill rule; not a full Shapley interaction or proof of information synergy."))
        for fill in sorted({row['fill'] for row in summary}):
            selected=[row for row in summary if row['fill']==fill]
            export_pairwise_matrix(root, name, fill, selected, len(regions))
            fig,axes=plt.subplots(1,3,figsize=(17,4))
            for axis,metric,title in zip(axes,["mse_interaction","excess_mse_vs_additive","output_nonadditivity_mse"],
                                         ["Joint loss vs summed single losses","Joint MSE vs additive prediction","Output nonadditivity MSE"]):
                positions=np.arange(len(selected))
                axis.bar(positions,[row['mean_'+metric] for row in selected])
                axis.errorbar(positions,[row['mean_'+metric] for row in selected],
                              yerr=[row['sem_'+metric] for row in selected],fmt='none',ecolor='black',capsize=2)
                axis.set_xticks(positions,[f"{row['patch_a']}+{row['patch_b']}" for row in selected],rotation=90)
                axis.axhline(0,color='black',linewidth=.7);axis.set_title(title);axis.set_ylabel('Mean (+/- SEM)')
            fig.suptitle(f'{name}: {fill} pairwise occlusion interaction')
            fig.tight_layout();fig.savefig(root/f'pair_metrics_{fill}.png',dpi=160);plt.close(fig)
        for sample in data["pair_examples"]:
            expected=sample['a']+sample['b']-sample['full']
            nonadd=(sample['joint']-expected).square().mean(0)
            excess=((sample['joint']-sample['gt']).square()-(expected-sample['gt']).square()).mean(0)
            fig,axes=plt.subplots(3,3,figsize=(12,11))
            images=[sample['gt'],sample['full'],sample['latent'],sample['a'],sample['b'],sample['joint'],expected]
            titles=['GT','Full latent','Latent (A:red / B:orange)','Only A removed','Only B removed','A+B removed','Additive prediction (unclipped metrics)']
            for axis,image,title in zip(axes.flat,images,titles):
                axis.imshow(image.squeeze(),cmap='gray',**({} if title.startswith('Latent') else dict(vmin=0,vmax=1)))
                axis.set_title(title)
            mark_region(axes[0,2],regions[sample['patch_a']],'red');mark_region(axes[0,2],regions[sample['patch_b']],'orange')
            artist=axes[2,1].imshow(nonadd,cmap='magma',vmin=0);axes[2,1].set_title('Output nonadditivity (squared)');fig.colorbar(artist,ax=axes[2,1],fraction=.046)
            signed_image(axes[2,2],excess,'Actual minus expected pixel MSE')
            for axis in axes.flat:axis.axis('off')
            m=sample['metrics']
            fig.suptitle(f"{name} | sample {sample['sample_index']} | {sample['patch_a']}+{sample['patch_b']} | {sample['fill']}\n"
                         f"MSE interaction={m['mse_interaction']:.4g}; excess vs additive={m['excess_mse_vs_additive']:.4g}; "
                         f"output nonadditivity={m['output_nonadditivity_mse']:.4g}")
            fig.tight_layout();fig.savefig(root/f"sample_{sample['sample_index']:06d}_pair_{sample['patch_a']}_{sample['patch_b']}_{sample['fill']}.png",dpi=150);plt.close(fig)
