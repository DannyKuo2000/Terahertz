"""Synchronize ExperimentsRecord_v2.xlsx with local training snapshots.

Run python update_experiments.py --dry-run first. As with train.py, only
use a trusted project: experiment.load_config executes Python config files.
No torch, Excel installation or third-party spreadsheet package is required.
"""
import argparse
import csv
import io
import json
import math
import os
import posixpath
import re
import sys
import tempfile
import xml.etree.ElementTree as ET
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from zipfile import BadZipFile, ZipFile, ZIP_DEFLATED

from experiment import DISTILLATION_MODES, load_config, teacher_model_name


ROOT = Path(__file__).resolve().parent
# Header names are those of the v2 workbook. New decoders reuse a sheet
# with the same number of architecture columns, keeping metric groups aligned.
EXTRA = {
    "ACLNet": ("MPRNet", ["base_channel", "num_res", "DNN 備註", "版本"]),
    "FFTformer": ("MPRNet", ["dim", "num_blocks", "refinement_blocks", "DNN 備註"]),
    "Concertormer": ("NAFNet", ["width", "middle_blk_num", "middle_heads", "enc_blk_nums",
                                "enc_heads", "dec_blk_nums", "dec_heads", "ffn_expansion_factor"]),
}
MODELS = ("Restormer", "NAFNet", "MPRNet", "SwinIR", *EXTRA)
METRICS = ("PSNR", "SSIM", "MSE")
MODES = {"standard": "Standard", "teacher_only": "Teacher only", "teacher_student": "TS",
         **{f"teacher_student_v{i}": f"TS v{i}" for i in (2, 3, 4)}}


def training_stats(path):
    """CSV is append-only. Rewinding to epoch N supersedes the old tail from N."""
    if not path.exists():
        return {}
    epochs = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if None in row or None in row.values():
                raise ValueError(f"{path.name} 欄位數不符，請確認寫入已完成")
            epoch = int(row["epoch"])
            loss = float(row["val_loss"])
            if epoch < 1 or not math.isfinite(loss):
                raise ValueError(f"無效的 epoch / val_loss ({epoch}, {loss})")
            while epochs and next(reversed(epochs)) >= epoch:
                epochs.popitem()
            epochs[epoch] = (loss, row)
    if not epochs:
        return {}
    result = {"總 Epoch": max(epochs)}
    rows = [pair[1] for pair in epochs.values()]
    if len(epochs) == max(epochs):
        result["最佳 Epoch"] = min(epochs, key=lambda i: epochs[i][0])
        if rows[0].get("timestamp"):
            date = datetime.fromisoformat(rows[0]["timestamp"]).date()
            result["實驗日期"] = (date - datetime(1899, 12, 30).date()).days
        if all(r.get("epoch_time_sec") for r in rows):
            result["訓練時間 (h)"] = round(sum(float(r["epoch_time_sec"]) for r in rows) / 3600, 5)
    if all(r.get("gpu_mem_allocated_mb") for r in rows):
        peak = max(float(r["gpu_mem_allocated_mb"]) for r in rows)
        result["峰值顯存 (GiB)"] = round(peak / 1024, 5)
    return result


def test_scores(folder, cfg):
    """Only use test results for this run's best weights, never validation scores."""
    best = cfg.TRAINING_CONFIG.get("best_model_name", "best_model.pth")
    path = folder / "metrics.json"
    if not path.exists():
        path = folder / (best + "_metrics.json")
    if not path.exists():
        return {}
    scores = json.loads(path.read_text(encoding="utf-8-sig"))
    ckpt = Path(str(scores.get("checkpoint", best)).replace("\\", "/"))
    if ckpt.name != best or ckpt.parent.name not in ("", folder.name):
        raise ValueError(f"{path.name} 的 checkpoint 不符 ({ckpt})")
    values = {}
    for key in METRICS:
        value = scores.get(key)
        if value is None:
            continue
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"{path.name} 的 {key} 不是有效數值")
        values[key] = value
    if not values:
        raise ValueError(f"{path.name} 找不到測試分數")
    return values


def display(value):
    if isinstance(value, (list, tuple)):
        return ",".join(map(str, value))
    if isinstance(value, float):
        return f"{value:.7g}"
    return value


def config_fields(cfg, backbone, headers):
    opt, train = cfg.MODEL_CONFIG, cfg.TRAINING_CONFIG
    mode = opt["training_mode"]
    data = getattr(cfg, "DATASET_CONFIG", {})
    enc = getattr(cfg, "ENCODER_CONFIG", {})
    batch = train.get("global_batch_size", train.get("batch_size"))
    fields = {"訓練模式": MODES[mode], "資料集": data.get("dataset_name"), "Seed": data.get("seed"),
              "Batch size": batch, "迭代次數": train.get("max_iterations")}
    if batch:
        fields["有效 Batch"] = batch * train.get("grad_accum_steps", 1)
        if train.get("distributed") is False:
            fields["每張 GPU 的 Batch"] = batch
    if data.get("valid_ratio") is not None:
        fields["資料切分"] = f"valid={data['valid_ratio']:.2%}"
    if isinstance(data.get("gt_binary"), bool):
        fields["GT 二值化"] = "是" if data["gt_binary"] else "否"
    if train.get("use_scheduler", True) and train.get("scheduler_type"):
        params = train.get("scheduler_params", {})
        fields["Scheduler"] = "/".join(str(display(v)) for v in
                                       [train["scheduler_type"], train.get("learning_rate"),
                                        params.get("T_max"), params.get("eta_min")] if v is not None)
    if train.get("use_shift_consistency"):
        fields["輸入平移"] = f"max_pixels: {train.get('shift_consistency_max_pixels', 1)}"

    arch = getattr(cfg, backbone.upper() + "_CONFIG", {})
    teacher = getattr(cfg, "TEACHER_CONFIG", getattr(cfg, "RESTORMER_261106_CONFIG", {}))
    if mode != "teacher_only":
        for key, value in arch.items():
            label = "refinement_blocks" if key == "num_refinement_blocks" else key
            if label in headers and 8 <= headers[label] < headers["DNN 參數量"]:
                fields[label] = display(value)
    if mode in DISTILLATION_MODES or mode == "teacher_only":
        tname = teacher_model_name(opt)
        if tname == "NAFNet":
            t = {**getattr(cfg, "NAFNET_CONFIG", {}), **teacher.get("teacher_nafnet", {})}
            keys = {"Teacher width": "width", "Teacher middle": "middle_blk_num",
                    "Teacher encoder": "enc_blk_nums", "Teacher decoder": "dec_blk_nums"}
        else:
            t = teacher
            keys = {"Teacher dim": "teacher_dim", "Teacher blocks": "teacher_num_blocks",
                    "Teacher heads": "teacher_heads", "Teacher refinement": "teacher_num_refinement_blocks"}
        fields.update({label: display(t.get(key)) for label, key in keys.items() if label in headers})
        fields["DNN 補充資訊"] = f"Teacher={tname}" + (" (fixed ONN + teacher)" if opt.get("fixed_teacher_and_onn") else "")
    if mode in DISTILLATION_MODES:
        terms = ("student_loss", "teacher_loss", "feature_distillation_loss", "output_distillation_loss")
        parts = [f"{key}={train.get(key, train.get('loss'))}" for key in terms if train.get(key, train.get("loss"))]
        parts += [f"{k}={v}" for k, v in teacher.items() if k.endswith("_weight")]
        fields["Loss 設定"] = ", ".join(parts)
    else:
        fields["Loss 設定"] = train.get("teacher_loss", train.get("loss")) if mode == "teacher_only" else train.get("loss")

    chain = getattr(cfg, "OPTICAL_CHAIN", enc.get("OPTICAL_CHAIN", []))
    if mode == "standard" and not getattr(cfg, "AUTOENCODER_CONFIG", {}).get("use_encoder", True):
        fields["光學架構"] = "無 Encoder"
        fields["ONN 參數量"] = 0
    elif chain:
        layers = [item["type"] for item in chain]
        fields["光學架構"] = f"{layers.count('material')} ONN, {layers.count('lens')} lens"
        # Each MaterialLayer owns a phase grid. Count occurrences, not definitions.
        if set(layers) <= {"source", "diffractive", "lens", "material", "sensor"}:
            grids = enc.get("material_configs", [])
            total = 0
            for layer in chain:
                if layer["type"] != "material":
                    continue
                grid = {**grids[layer["index"]], **layer.get("params", {})}
                h, w = grid["block_size"]
                total += math.ceil(grid["num_size"] / h) * math.ceil(grid["num_size"] / w)
            fields["ONN 參數量"] = total
        if "active_sensor_noise" in enc:
            fields["Sensor noise"] = "Enabled" if enc["active_sensor_noise"] else "None"
        dx = next((p["dx"] for p in enc.get("diffractive_configs", []) if "dx" in p), None)
        if dx:
            size = f"{dx * 1e6:g} μm"
            if "material" in layers and enc.get("material_configs"):
                block = enc["material_configs"][0].get("block_size", ())
                if block:
                    size += " / " + "×".join(map(str, block))
            fields["像素尺寸 / ONN 像素"] = size
    return fields


def result_prefix(cfg):
    # Simulation dx is not the separate "Test on 250um" test condition.
    transforms = getattr(cfg, "ENCODER_CONFIG", {}).get("transform_configs", [])
    binary_input = any(t.get("binary") for t in transforms)
    binary_output = getattr(cfg, "TESTING_CONFIG", {}).get("binary_output_for_metrics", False)
    if binary_output and not binary_input:
        raise ValueError("只有輸出二值化，v2 沒有相符的測試欄")
    if binary_input:
        return "輸入輸出二值化" if binary_output else "輸入二值化"
    return "Best"


def parameter_counts(cfg):
    # Optional: constructing the model requires the training environment.
    try:
        from model.model_factory import build_model
    except ModuleNotFoundError as exc:
        raise ValueError(f"--count-params 需要訓練環境，缺少 {exc.name}。可省略此選項執行一般同步") from exc
    model = build_model(cfg)
    encoder = getattr(model, "encoder", None)
    optical = sum(p.numel() for p in encoder.parameters()) if encoder is not None else 0
    return {"ONN 參數量": optical, "DNN 參數量": sum(p.numel() for p in model.parameters()) - optical}

# Keep every unrelated XLSX part (especially native chart drawings) intact.
MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG = "http://schemas.openxmlformats.org/package/2006/relationships"
X = "{" + MAIN + "}"
RID = "{" + REL + "}id"
ET.register_namespace("x", MAIN)
ET.register_namespace("r", REL)


def col(number):
    prefix, index = divmod(number - 1, 26)
    return (col(prefix) if prefix else "") + chr(65 + index)


def resolve(part, target):
    return posixpath.normpath(posixpath.join(posixpath.dirname(part), target)).lstrip("/")


def relfile(part):
    directory, name = posixpath.split(part)
    return f"{directory}/_rels/{name}.rels"


def string(node):
    return "".join(t.text or "" for t in node.iter(X + "t"))


def write(cell, value, formula=False):
    style, address = cell.get("s"), cell.get("r")
    cell.clear()
    cell.set("r", address)
    if style:
        cell.set("s", style)
    if value is None:
        return
    if formula:
        ET.SubElement(cell, X + "f").text = value
    elif isinstance(value, str):
        cell.set("t", "inlineStr")
        ET.SubElement(ET.SubElement(cell, X + "is"), X + "t").text = value
    else:
        if not math.isfinite(value):
            raise ValueError(f"{address} 不是有限數值")
        ET.SubElement(cell, X + "v").text = str(value)


class Sheet:
    def __init__(self, book, name, path):
        self.book, self.name, self.path = book, name, path
        self.xml = book.xml(path)
        self.data = self.xml.find(X + "sheetData")
        self.rows = {int(row.get("r")): row for row in self.data}
        self.cells = {c.get("r"): c for c in self.data.iter(X + "c")}
        self.headers = {self.read(col(i) + "6"): i for i in range(2, 65) if self.read(col(i) + "6")}
        part = self.xml.find(f"{X}tableParts/{X}tablePart")
        if part is None:
            raise ValueError(f"{name} 缺少 v2 的 Excel 表格")
        target = next(r.get("Target") for r in book.xml(relfile(path)) if r.get("Id") == part.get(RID))
        self.table_path = resolve(path, target)
        self.table = book.xml(self.table_path)
        self.last = int(re.search(r"\d+$", self.table.get("ref"))[0])

    def read(self, address):
        cell = self.cells.get(address)
        if cell is None:
            return None
        if cell.get("t") == "inlineStr":
            return string(cell)
        value = cell.findtext(X + "v")
        if cell.get("t") == "s":
            return self.book.strings[int(value)]
        return value

    def put(self, row, i, value, formula=False):
        address = f"{col(i)}{row}"
        cell = self.cells.get(address)
        if cell is None:
            cell = ET.Element(X + "c", r=address)
            self.cells[address] = cell
            self.rows[row].append(cell)
            self.rows[row][:] = sorted(self.rows[row], key=lambda c: (len(c.get("r")), c.get("r")))
        if cell.find(X + "f") is not None and not formula:
            return False
        if self.read(address) == str(value) and value is not None:
            return False
        write(cell, value, formula)
        self.book.changed.add(self.path)
        return True

    def grow(self, count):
        old, new = self.last, self.last + count
        if any(i in self.rows for i in range(old + 1, new + 1)):
            raise ValueError(f"{self.name} 表格下方已有內容，未覆蓋")
        for i in range(old + 1, new + 1):
            row = deepcopy(self.rows[old])
            row.set("r", str(i))
            row.attrib.pop("hidden", None)
            for c in row:
                address = re.sub(r"\d+$", str(i), c.get("r"))
                c.set("r", address)
                write(c, None)
                self.cells[address] = c
            self.data.append(row)
            self.rows[i] = row
        self.last = new
        for node in (self.table, self.table.find(X + "autoFilter"), self.xml.find(X + "dimension")):
            if node is not None:
                node.set("ref", re.sub(r"\d+$", str(new), node.get("ref")))
        for node in self.xml.iter():
            if node.get("sqref"):
                node.set("sqref", re.sub(fr"(:[A-Z]+){old}\b", rf"\g<1>{new}", node.get("sqref")))
            if node.tag in (X + "f", X + "formula", X + "formula1") and node.text:
                node.text = re.sub(fr"(:\$?[B-K]\$?){old}\b", rf"\g<1>{new}", node.text)
        self.book.changed.update((self.path, self.table_path))

    def add_links(self, detail, start):
        """Expand the comparison table and dropdown together."""
        old = self.last
        self.grow(detail.last - start + 1)
        for index, row in enumerate(range(start, detail.last + 1), old + 1):
            def link(i):
                ref = f"'{detail.name}'!${col(i)}${row}"
                return f'IF({ref}="","",{ref})'

            formulas = [link(2), f'IF(B{index}="","","{detail.name}")', link(3), link(5), link(6), link(7)]
            for offset in range(3):
                expr = '""'
                for t, test in reversed(list(enumerate(("Best_model", "250 μm", "Binary input", "Binary input output")))):
                    score = link(detail.headers["Best PSNR (dB)"] + offset + 3 * t)
                    expr = f'IF($C$5="{test}",{score},{expr})'
                formulas.append(expr)
            for i, formula in enumerate(formulas + [link(4)], 2):
                self.put(index, i, formula, formula=True)

    def promote(self, detail, row):
        """Place an added run in the first spare comparison slot, keeping all links."""
        # Excel may combine adjacent v2 Backbone formulas when the user saves.
        # Expand only that exact pattern before moving individual formula rows.
        shared = {}
        for i in range(26, self.last + 1):
            formula = self.cells[f"C{i}"].find(X + "f")
            if formula is None or formula.get("t") != "shared":
                continue
            key = formula.get("si")
            if formula.text and re.fullmatch(fr'IF\(B{i}="","","[A-Za-z0-9_]+"\)', formula.text):
                shared[key] = (i, formula.text)
            if key in shared:
                base, text = shared[key]
                formula.clear()
                formula.text = text.replace(f"B{base}=", f"B{i}=")
        vacant = None
        for index in range(26, self.last + 1):
            formula = self.cells[f"B{index}"].findtext(X + "f") or ""
            match = re.search(r"'?([A-Za-z0-9_]+)'?!\$B\$(\d+)", formula)
            if not match or match[1] not in self.book.sheets:
                continue
            target, number = self.book.sheets[match[1]], int(match[2])
            if target is detail and number == row:
                if vacant:
                    # The Backbone column alone refers to its own summary row.
                    pairs = [(self.cells[c + str(vacant)], self.cells[c + str(index)])
                             for c in "BCDEFGHIJK"]
                    if not all(cell.findtext(X + "f") and not cell.find(X + "f").attrib
                               for pair in pairs for cell in pair):
                        return
                    for i, (left, right) in enumerate(pairs, 2):
                        a, b = left.findtext(X + "f"), right.findtext(X + "f")
                        if i == 3:
                            a = a.replace(f"B{vacant}=", f"B{index}=")
                            b = b.replace(f"B{index}=", f"B{vacant}=")
                        self.put(vacant, i, b, formula=True)
                        self.put(index, i, a, formula=True)
                return
            if not vacant and not target.read(f"B{number}") and not target.read(f"C{number}"):
                vacant = index


class Workbook:
    def __init__(self, raw):
        with ZipFile(io.BytesIO(raw)) as archive:
            self.parts = {p: archive.read(p) for p in archive.namelist()}
        self.trees, self.changed = {}, set()
        self.wb = self.xml("xl/workbook.xml")
        self.rels = self.xml(relfile("xl/workbook.xml"))
        self.strings = [string(node) for node in self.xml("xl/sharedStrings.xml")] if "xl/sharedStrings.xml" in self.parts else []
        self.sheets = {}
        paths = {r.get("Id"): resolve("xl/workbook.xml", r.get("Target")) for r in self.rels}
        for item in self.wb.find(X + "sheets"):
            name = item.get("name")
            if name in (*MODELS, "綜合比較"):
                self.sheets[name] = Sheet(self, name, paths[item.get(RID)])
        if "綜合比較" not in self.sheets or "Restormer" not in self.sheets:
            raise ValueError("請指定 ExperimentsRecord_v2.xlsx，原始 v1 格式不適用")
        self.summary = self.sheets["綜合比較"]

    def xml(self, path):
        if path not in self.trees:
            self.trees[path] = ET.fromstring(self.parts[path])
        return self.trees[path]

    def add_backbone(self, name):
        template, labels = EXTRA[name]
        base = self.sheets[template]
        sheets = self.wb.find(X + "sheets")
        number = max([int(s.get("sheetId")) for s in sheets] +
                     [int(s.table.get("id")) for s in self.sheets.values()]) + 1
        while f"xl/tables/table{number}.xml" in self.parts or f"xl/worksheets/sheet{number}.xml" in self.parts:
            number += 1
        path = f"xl/worksheets/sheet{number}.xml"
        table_path = f"xl/tables/table{number}.xml"
        # Retain the template's namespace bindings, including mc:Ignorable prefixes.
        self.parts[path] = self.parts[base.path]
        self.parts[table_path] = self.parts[base.table_path]
        sheet = self.trees[path] = deepcopy(base.xml)
        table = self.trees[table_path] = deepcopy(base.table)
        for key in ("name", "displayName"):
            table.set(key, "Log" + name)
        table.set("id", str(number))
        for key in ("sortState", "autoFilter"):
            node = table.find(X + key)
            if key == "sortState" and node is not None:
                table.remove(node)
            elif node is not None:
                node[:] = []
        # Never copy user comments, drawings, filter state or Excel revision IDs.
        for node in list(sheet):
            if node.tag in (X + "drawing", X + "legacyDrawing", X + "hyperlinks", X + "extLst"):
                sheet.remove(node)
        for root in (sheet, table):
            for node in root.iter():
                for k in list(node.attrib):
                    if k.endswith("}uid"):
                        del node.attrib[k]
                for k in ("tabSelected", "hidden"):
                    node.attrib.pop(k, None)
        for c in sheet.iter(X + "c"):
            if int(re.search(r"\d+$", c.get("r"))[0]) >= 7:
                write(c, None)
        sheet.find(f"{X}tableParts/{X}tablePart").set(RID, "rId1")
        links = self.trees[relfile(path)] = ET.Element(f"{{{PKG}}}Relationships")
        ET.SubElement(links, f"{{{PKG}}}Relationship", Id="rId1", Type=REL + "/table", Target="/" + table_path)
        rid = "rIdLog" + name
        ET.SubElement(sheets, X + "sheet", {"name": name, "sheetId": str(number), RID: rid})
        ET.SubElement(self.rels, f"{{{PKG}}}Relationship", Id=rid, Type=REL + "/worksheet", Target="/" + path)
        types = self.xml("[Content_Types].xml")
        for part, kind in ((path, "worksheet"), (table_path, "table")):
            ET.SubElement(types, "{http://schemas.openxmlformats.org/package/2006/content-types}Override",
                          PartName="/" + part,
                          ContentType=f"application/vnd.openxmlformats-officedocument.spreadsheetml.{kind}+xml")
        self.changed.update((path, table_path, relfile(path), relfile("xl/workbook.xml"), "[Content_Types].xml"))
        target = self.sheets[name] = Sheet(self, name, path)
        target.put(2, 2, name + " 實驗與模型設定")
        target.put(3, 2, name)
        target.put(3, 3, "架構依 checkpoint 目錄內的設定快照填寫。")
        for i, label in enumerate(labels, 8):
            target.put(6, i, label)
            table.find(X + "tableColumns")[i-2].set("name", label)
        target.headers = {target.read(col(i) + "6"): i for i in base.headers.values()}
        self.summary.add_links(target, 7)
        return target

    def save(self, path):
        # Excel refreshes dependent cells and charts on opening.
        calc = self.wb.find(X + "calcPr")
        if calc is None:
            calc = ET.SubElement(self.wb, X + "calcPr")
        calc.set("fullCalcOnLoad", "1")
        self.changed.add("xl/workbook.xml")
        for key in sorted(self.changed):
            # Preserve namespace names referenced by Excel's mc:Ignorable.
            root = self.trees[key]
            raw = self.parts.get(key, b"")
            if raw:
                for _, (prefix, uri) in ET.iterparse(io.BytesIO(raw), events=("start-ns",)):
                    if prefix and not re.fullmatch(r"ns\d+", prefix):
                        ET.register_namespace(prefix, uri)
                        if prefix in root.get("{http://schemas.openxmlformats.org/markup-compatibility/2006}Ignorable", "").split():
                            if not any(n.tag.startswith("{"+uri+"}") or any(k.startswith("{"+uri+"}") for k in n.attrib)
                                       for n in root.iter()):
                                root.set("xmlns:" + prefix, uri)
            # System.IO.Packaging requires unprefixed <Types> and <Relationships>.
            if key.endswith(".rels") or key == "[Content_Types].xml":
                ET.register_namespace("", root.tag[1:].split("}")[0])
            self.parts[key] = ET.tostring(root, encoding="utf-8", xml_declaration=True)
        with ZipFile(path, "w", ZIP_DEFLATED) as archive:
            for key, content in self.parts.items():
                archive.writestr(key, content)

def matching_row(sheet, run):
    matches, by_path = [], []
    free = None
    for i in range(7, sheet.last + 1):
        name = sheet.read(f"C{i}")
        path = (sheet.read(col(sheet.headers["設定檔路徑"]) + str(i)) or "").replace("\\", "/")
        if Path(path).parent.name.casefold() == run.casefold():
            by_path.append(i)
        if name and name.casefold() == run.casefold():
            matches.append(i)
        if not name and not free and not any(c.find(X + "f") is not None or sheet.read(c.get("r"))
                                             for c in sheet.rows[i]):
            free = i
    if len(set(matches + by_path)) > 1:
        raise ValueError(f"{run} 對應多列 {sorted(set(matches + by_path))}，請先確認實驗名稱與路徑")
    if matches or by_path:
        return (matches or by_path)[0], False
    if free is None:
        free = sheet.last + 1
        sheet.grow(20)
        sheet.book.summary.add_links(sheet, free)
    return free, True


def synchronize(book, root, runs=(), count_params=False):
    ids = [s.read(f"B{i}") for s in book.sheets.values() if s is not book.summary
           for i in range(7, s.last + 1) if s.read(f"B{i}")]
    if len(set(v.casefold() for v in ids)) != len(ids):
        raise ValueError("活頁簿已有重複的實驗 ID，請先修正")
    last_id = max((int(v[1:]) for v in ids if re.fullmatch(r"[Ee]\d+", v)), default=0)
    source = root / "checkpoints_weights"
    folders = {p.name: p for p in source.iterdir() if p.is_dir() and
               any((p / f).is_file() for f in ("config.py", "resume_config.py"))}
    if not folders:
        raise ValueError(f"在 {source} 找不到實驗設定快照")
    missing = set(runs) - folders.keys()
    if missing:
        raise ValueError(f"找不到實驗快照：{', '.join(sorted(missing))}")
    added = updated = warnings = 0
    for run in sorted(runs or folders):
        folder = folders[run]
        snapshot = folder / "resume_config.py"
        if not snapshot.is_file():
            snapshot = folder / "config.py"
        try:
            cfg = load_config(snapshot.resolve())
            options = cfg.MODEL_CONFIG
            decoder = (teacher_model_name(options) if options["training_mode"] == "teacher_only"
                       else options["model_name"])
            backbone = next((name for name in MODELS if name.lower() == decoder.lower()), None)
            if not backbone:
                raise ValueError(f"v2 不支援 {decoder}")
            target = cfg.TRAINING_CONFIG.get("checkpoints_weights_save_dir")
            if target and Path(str(target).replace("\\", "/")).name.casefold() != run.casefold():
                raise ValueError("設定檔的訓練目錄與實驗名稱不符")
            headers = book.sheets[backbone].headers if backbone in book.sheets else {
                k: i for i, k in enumerate([*EXTRA[backbone][1], "DNN 參數量"], 8)}
            fields = config_fields(cfg, backbone, headers)
            fields["設定檔路徑"] = snapshot.relative_to(root).as_posix()
            if count_params:
                fields.update(parameter_counts(cfg))
        except Exception as exc:
            raise ValueError(f"{snapshot} 載入失敗：{exc}") from exc

        # Data sources are independent. A partial log should not erase results.
        stats, scores = {}, {}
        try:
            stats = training_stats(folder / "training_log.csv")
        except (KeyError, ValueError, OSError, csv.Error) as exc:
            warnings += 1
            print(f"[略過訓練紀錄] {run}: {exc}")
        try:
            raw = test_scores(root / "results" / run, cfg)
            if raw:
                prefix = result_prefix(cfg)
                scores = {f"{prefix} {k}" + (" (dB)" if k == "PSNR" else ""): v for k, v in raw.items()}
        except (ValueError, OSError, TypeError) as exc:
            warnings += 1
            print(f"[略過測試結果] {run}: {exc}")

        s = book.sheets.get(backbone) or book.add_backbone(backbone)
        row, new = matching_row(s, run)
        values = {}
        if new:
            values["實驗名稱"] = run
        if not s.read(f"B{row}"):
            last_id += 1
            values["實驗 ID"] = f"E{last_id:03d}"
        # Keep existing classifications, research notes and manual status.
        for label, value in fields.items():
            if label not in s.headers or value in (None, ""):
                continue
            existing = s.read(col(s.headers[label]) + str(row))
            if existing and label in ("資料集", "GT 二值化", "DNN 補充資訊"):
                continue
            values[label] = value
        values.update(stats)
        values.update(scores)
        changed = [key for key, v in values.items() if s.put(row, s.headers[key], v)]
        if changed:
            if new:
                book.summary.promote(s, row)
            s.rows[row].set("ht", str(max(float(s.rows[row].get("ht", 0)), 66 if "Loss 設定" in changed else 39)))
            s.rows[row].set("customHeight", "1")
            added += int(new)
            updated += int(not new)
            kind = "新增" if new else "更新"
            print(f"[{kind}] {s.read('B'+str(row))} {run} ({len(changed)} 欄，測試 {len(scores)}/3)")
    print(f"新增 {added} 筆，更新 {updated} 筆，警告 {warnings} 項。")
    return added, updated, warnings


def main(argv=None):
    parser = argparse.ArgumentParser(description="將訓練快照、CSV 和測試結果同步到 Excel v2。")
    parser.add_argument("--root", type=Path, default=ROOT, help="專案根目錄")
    parser.add_argument("--workbook", type=Path, help="來源，預設為專案內的 ExperimentsRecord_v2.xlsx")
    parser.add_argument("--output", type=Path, help="另存新檔，預設備份後直接更新來源")
    parser.add_argument("--run", action="append", help="只同步指定的實驗資料夾名稱，可重複指定")
    parser.add_argument("--dry-run", action="store_true", help="只預覽，不寫入 Excel")
    parser.add_argument("--count-params", action="store_true", help="另外建立模型統計參數量，需要專案訓練環境")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    src = (args.workbook or root / "ExperimentsRecord_v2.xlsx").resolve()
    out = args.output.resolve() if args.output else src
    if out.suffix.lower() != ".xlsx" or src.suffix.lower() != ".xlsx":
        raise ValueError("只支援 .xlsx")
    if not args.dry_run and out != src and out.exists():
        raise FileExistsError(f"輸出已存在，請選擇其他檔名：{out}")
    lock = out.with_name("~$" + out.name)
    if not args.dry_run and lock.exists():
        raise PermissionError(f"請先儲存並關閉 {out.name}，或用 --output 另存")
    original = src.read_bytes()
    book = Workbook(original)
    synchronize(book, root, set(args.run or []), args.count_params)
    if args.dry_run:
        print("預覽完成，未寫入 Excel。")
        return
    if not book.changed and src == out:
        print("沒有變動，保留原檔。")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        pending = Path(temp) / out.name
        if book.changed:
            book.save(pending)
        else:
            pending.write_bytes(original)
        checked = Workbook(pending.read_bytes())
        if set(checked.sheets) != set(book.sheets):
            raise ValueError("匯出後工作表不一致，已取消寫入")
        if lock.exists() or (src == out and src.read_bytes() != original) or (src != out and out.exists()):
            raise PermissionError("檔案已開啟或變更，請重新執行")
        if src == out:
            backups = src.parent / "experiment_backups"
            backups.mkdir(exist_ok=True)
            backup = backups / f"{src.stem}_{datetime.now():%Y%m%d_%H%M%S_%f}.xlsx"
            with backup.open("xb") as stream:
                stream.write(original)
            print(f"備份：{backup}")
        os.replace(pending, out)
    print(f"已儲存：{out}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, BadZipFile, ET.ParseError) as error:
        sys.exit(f"同步失敗：{error}")

