"""AI Hub 경구약제 '조합' 데이터에서 학습에 더할 사진을 골라, Colab에 올릴 묶음 폴더(aihub_pack)로 만듭니다.

AI Hub는 해외 IP(Colab 서버 포함)에서의 다운로드를 막습니다. 그래서 이 스크립트는 한국에 있는 내 PC에서 실행합니다.
1. 허용된 Training 조합 라벨 TL_1, TL_3~8 (합쳐 약 52MB)을 받아 노트북 1-5와 같은 기준으로 점검
2. 사진을 고름: Kaggle 검증과 같은 약 조합 제외, 새 약마다 학습 20장 + 검증 조합 1개, 약한 약 보강.
   한 조합은 같은 배치를 카메라 각도만 바꿔(70° · 75° · 90°) 3장 찍은 것이라, 각도마다 고르게 나눠 뽑음
3. 필요한 이미지 zip(TS_k, 개당 약 3.4GB)만 하나씩 받으면서 풀어, 고른 사진만 꺼내고 지움 (디스크는 zip 하나 크기만큼만 필요)
4. 결과: <out>/aihub_pack/ (aihub_pack.json + images/) → VS Code 탐색기에서 폴더 우클릭 → Upload to Colab
   (사진을 한 장씩 올리므로 큰 zip 하나보다 안정적. 올라가는 곳 /content/aihub_pack = 노트북 0장 AIHUB_PACK 기본값)

대회 규칙: TL_2_조합.zip · TS_2_조합.zip (Kaggle 데이터의 원본)은 파일 이름과 filekey 두 가지로 막습니다.
AI Hub API key는 실행 중 화면에 보이지 않게 입력받아 다운로드 요청 헤더에만 쓰고, 저장하거나 출력하지 않습니다.

usage: python aihub_pack.py --split <이전 실행의 split.json> [--out 폴더] [--per-class 20] [--max-zips 7]
"""
import argparse
import bisect
import http.client
import io
import json
import math
import os
import random
import re
import shutil
import struct
import sys
import tarfile
import time
import unicodedata
import urllib.error
import urllib.request
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from getpass import getpass
from pathlib import Path, PurePosixPath

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DATASET = 576
API = f"https://api.aihub.or.kr/down/0.6/{DATASET}.do"
ZIP_IDS = [k for k in range(1, 9) if k != 2]          # 2번 묶음(TL_2 · TS_2)은 대회 규칙상 사용 금지
FORBIDDEN = {"TL_2_조합.zip", "TS_2_조합.zip"}
FORBIDDEN_KEYS = {66066, 66155}
KEYS = {**{f"TL_{k}_조합.zip": 66064 + k for k in range(1, 9)},   # AI Hub 파일 목록(2026-12-15 확인)
        **{f"TS_{k}_조합.zip": 66153 + k for k in range(1, 9)}}
IMAGE_NAME = re.compile(r"[\w.-]+\.(png|jpe?g)", re.I)
SEED = 42                                               # 같은 설정이면 언제나 같은 사진을 고름 (노트북 분할 seed와 같음)


def nfc(name):
    return unicodedata.normalize("NFC", name)


def pills_in_name(name):
    """파일명 'K-001900-016551-..._0_2_...png' 앞부분에 적힌 알약 코드 목록 (노트북 1-3과 같음)."""
    return Path(name).stem.split("_", 1)[0].removeprefix("K-").split("-")


def code_to_cat(code):
    digits = re.sub(r"\D", "", str(code))
    return int(digits) if digits else None


def valid_box(b, width, height):
    return (isinstance(b, (list, tuple)) and len(b) == 4
            and all(isinstance(v, (int, float)) and math.isfinite(v) for v in b)
            and b[0] >= 0 and b[1] >= 0 and b[2] > 0 and b[3] > 0
            and b[0] + b[2] <= width and b[1] + b[3] <= height)


# ---------------------------------------------------------------- 다운로드
class Concat(io.RawIOBase):
    """분할 파일(.part0, .part1, ...)을 합치지 않고 이어 붙인 하나의 파일처럼 읽습니다 (디스크를 두 배로 쓰지 않으려고)."""

    def __init__(self, paths):
        self.files = [open(p, "rb") for p in paths]
        sizes = [os.path.getsize(p) for p in paths]
        self.starts = [sum(sizes[:i]) for i in range(len(sizes))]
        self.size, self.pos = sum(sizes), 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: 0, 1: self.pos, 2: self.size}[whence] + offset
        return self.pos

    def readinto(self, buf):
        if self.pos >= self.size:
            return 0
        i = bisect.bisect_right(self.starts, self.pos) - 1
        fh = self.files[i]
        fh.seek(self.pos - self.starts[i])
        end = self.starts[i + 1] if i + 1 < len(self.starts) else self.size
        n = fh.readinto(memoryview(buf)[:min(len(buf), end - self.pos)])
        self.pos += n
        return n

    def close(self):
        for fh in self.files:
            fh.close()
        super().close()


def open_zip(folder, name):
    """folder 안의 name(또는 name.part*)을 ZipFile로 엽니다."""
    whole = [p for p in folder.iterdir() if nfc(p.name) == name]
    if whole:
        return zipfile.ZipFile(whole[0])
    parts = sorted((p for p in folder.iterdir() if nfc(p.name).startswith(name + ".part")),
                   key=lambda p: int(re.sub(r"\D", "", p.name.rsplit(".part", 1)[1]) or 0))
    if not parts:
        return None
    return zipfile.ZipFile(io.BufferedReader(Concat(parts), 1 << 20))


class Downloader:
    def __init__(self):
        self.key = None

    def ensure_key(self):
        if self.key is None:
            self.key = getpass("AI Hub API key (입력이 화면에 보이지 않습니다. 붙여 넣고 Enter): ").strip()
            if not self.key:
                raise SystemExit("API key가 비어 있습니다.")

    def fetch(self, names, dest):
        """허용된 파일만 AI Hub API로 받아, tar를 디스크에 두지 않고 받으면서 dest에 풉니다 (여러 스레드에서 동시에 불러도 됨)."""
        assert not FORBIDDEN & set(names), f"사용 금지 파일: {FORBIDDEN & set(names)}"
        filekeys = [KEYS[n] for n in names]
        assert not FORBIDDEN_KEYS & set(filekeys), "사용 금지 filekey"
        self.ensure_key()
        dest.mkdir(parents=True, exist_ok=True)
        tag = names[0].removesuffix(".zip") if len(names) == 1 else f"{len(names)}개 파일"
        req = urllib.request.Request(f"{API}?fileSn={','.join(map(str, filekeys))}", headers={"apikey": self.key})
        print(f"AI Hub에서 받는 중: {', '.join(names)}", flush=True)
        t0, done, next_report = time.time(), 0, 256 * 1024**2
        try:
            resp = urllib.request.urlopen(req, timeout=120)
        except urllib.error.HTTPError as e:
            body = e.read()[:2000].decode("utf-8", "replace").replace(self.key, "***")
            raise RuntimeError(f"다운로드 실패 (HTTP {e.code}): {body.strip()}\n"
                               "→ 데이터셋 576 다운로드 승인과 API key를 확인하세요.") from None
        total = int(resp.headers.get("Content-Length") or 0)
        got = []
        with resp, tarfile.open(fileobj=resp, mode="r|*") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                base = nfc(PurePosixPath(member.name.replace("\\", "/")).name)
                if base.split(".part")[0] in FORBIDDEN:
                    raise RuntimeError(f"사용 금지 파일이 왔습니다: {base} (받은 내용을 지우세요: {dest})")
                if base in ("", ".", ".."):
                    continue
                with tf.extractfile(member) as src, (dest / base).open("wb") as out:
                    while chunk := src.read(8 * 1024**2):
                        out.write(chunk)
                        done += len(chunk)
                        if done >= next_report:
                            size = f" / {total / 1024**3:.1f}GB" if total else ""
                            print(f"  [{tag}] {done / 1024**3:.1f}GB{size} ({done / 1024**2 / max(1, time.time() - t0):.1f}MB/s)", flush=True)
                            next_report += 512 * 1024**2
                got.append(base)
        print(f"  [{tag}] 받기 완료: 파일 {len(got)}개, {done / 1024**2:.0f}MB, {(time.time() - t0) / 60:.0f}분", flush=True)
        return got


# ---------------------------------------------------------------- 라벨 점검 (노트북 1-5와 같은 기준)
def read_labels(label_dir, kaggle_names):
    raw, dup_names, issues, categories = {}, set(), Counter(), {}
    for k in ZIP_IDS:
        zf = open_zip(label_dir, f"TL_{k}_조합.zip")
        if zf is None:
            raise SystemExit(f"TL_{k}_조합.zip을 찾지 못했습니다: {label_dir}")
        with zf:
            for info in zf.infolist():
                if not info.filename.lower().endswith(".json"):
                    continue
                try:
                    data = json.loads(zf.read(info).decode("utf-8-sig"))
                    images = {im["id"]: im for im in data["images"]}
                except (ValueError, KeyError, TypeError, UnicodeDecodeError):
                    issues["JSON을 읽을 수 없음"] += 1
                    continue
                for a in data.get("annotations", []):
                    im = images.get(a.get("image_id"))
                    if im is None:
                        issues["어느 사진의 박스인지 모름"] += 1
                        continue
                    name = Path(str(im.get("file_name", "")).replace("\\", "/")).name
                    entry = raw.setdefault(name, {"zip": k, "width": im.get("width"), "height": im.get("height"),
                                                  "angle": str(im.get("camera_la")), "boxes": [], "dirs": {}})
                    if entry["zip"] != k:
                        dup_names.add(name)
                        continue
                    # AI Hub 라벨의 category_id는 모든 약이 1("Drug")이라, 약 코드(drug_N 'K-000250' → 250)를 클래스로 씀
                    cat = code_to_cat(im.get("drug_N"))
                    if cat is not None and im.get("dl_name"):
                        categories.setdefault(cat, str(im["dl_name"]))
                    entry["boxes"].append((cat, a.get("bbox")))
                    entry["dirs"][cat] = im.get("drug_dir")
    if dup_names:
        issues["다른 묶음에 같은 사진 (중복)"] = len(dup_names)

    index = {}
    for name, e in sorted(raw.items()):
        w, h = e["width"], e["height"]
        if name in kaggle_names:
            issues["Kaggle 학습 사진과 같은 이름"] += 1
            continue
        if not (isinstance(w, int) and isinstance(h, int)) or any(c is None for c, _ in e["boxes"]):
            issues["크기나 클래스 정보 없음"] += 1
            continue
        if not all(valid_box(b, w, h) for _, b in e["boxes"]):
            issues["이미지 밖으로 나가거나 크기가 0인 박스"] += 1
            continue
        uniq = defaultdict(set)
        for c, b in e["boxes"]:
            uniq[tuple(b)].add(c)
        if any(len(cs) > 1 for cs in uniq.values()):
            issues["같은 박스에 다른 클래스"] += 1
            continue
        cats = [next(iter(cs)) for cs in uniq.values()]
        if sorted(cats) != sorted(code_to_cat(x) for x in pills_in_name(name)):
            issues["파일명 속 알약과 라벨이 다름 (누락 등)"] += 1
            continue
        index[name] = {"zip": e["zip"], "width": w, "height": h, "angle": e["angle"],
                       "combo": tuple(sorted(pills_in_name(name))),
                       "boxes": [(c, *map(float, b)) for b, cs in uniq.items() for c in cs], "dirs": e["dirs"]}
    return index, issues, categories


# ---------------------------------------------------------------- 사진 고르기
def spread(total, keys, offset=0):
    """total장을 keys(촬영 각도)에 고르게 나눔. 나눠떨어지지 않는 나머지는 offset부터 돌아가며 1장씩."""
    k = len(keys)
    return {key: total // k + ((i - offset) % k < total % k) for i, key in enumerate(keys)}


def select(index, kaggle_classes, val_combos, per_class, val_per_class, boost, max_zips):
    pool = {n: v for n, v in index.items() if v["combo"] not in val_combos}
    cats_of = {n: {b[0] for b in v["boxes"]} for n, v in pool.items()}
    new_classes = sorted(set().union(*cats_of.values()) - kaggle_classes)
    new_set = set(new_classes)
    angles = sorted({v["angle"] for v in pool.values()})

    # 목표는 (약, 촬영 각도)마다 셉니다. 약만 세면 이름 순서상 70° 사진이 먼저 뽑혀
    # (12/15 묶음: 학습 310장 중 298장이 70°), 테스트에 고르게 섞인 75° · 90° 사진을 거의 못 배웁니다.
    def need_keys(n):
        a = pool[n]["angle"]
        return [(c, a) for c in cats_of[n] if c in new_set] + \
               [(c, pool[n]["dirs"].get(c), a) for c in cats_of[n] if c in boost]

    supply = Counter(key for n in pool for key in need_keys(n))
    train_goal = {(c, a): t for c in new_classes for a, t in spread(per_class, angles, c).items()}
    target = {key: t + val_per_class for key, t in train_goal.items()}   # zip 고르기용: 검증 조합 몫(각도마다 1장) 포함
    for c, n_extra in boost.items():
        keys = sorted((key for key in supply if len(key) == 3 and key[0] == c), key=str)   # (약, 면, 각도)
        if keys:
            target.update({key: math.ceil(n_extra / len(keys)) for key in keys})
    target = {key: min(t, supply[key]) for key, t in target.items()}

    by_zip = defaultdict(Counter)
    for n in pool:
        by_zip[pool[n]["zip"]].update(need_keys(n))
    left, zips = dict(target), []
    while len(zips) < max_zips and any(v > 0 for v in left.values()):
        gain = {k: sum(min(by_zip[k][key], need) for key, need in left.items() if need > 0)
                for k in ZIP_IDS if k not in zips}
        k = max(sorted(gain), key=gain.get) if gain else None
        if k is None or gain[k] == 0:
            break
        zips.append(k)
        left = {key: max(0, need - by_zip[k][key]) for key, need in left.items()}
    zips.sort()

    cand = sorted(n for n in pool if pool[n]["zip"] in zips)
    by_combo = defaultdict(list)
    for n in cand:
        by_combo[pool[n]["combo"]].append(n)
    combos_with = defaultdict(set)
    for n in cand:
        for c in cats_of[n]:
            combos_with[c].add(pool[n]["combo"])

    held = set()
    for c in sorted(new_classes, key=lambda c: (len(combos_with[c]), c)):
        have = sum(cb in combos_with[c] for cb in held)
        free = sorted(combos_with[c] - held, key=lambda cb: (len(cats_of[by_combo[cb][0]] & new_set), cb))
        while have < val_per_class and free and (len(free) - 1) * 3 >= per_class:
            held.add(free.pop(0))
            have += 1
    val_names = sorted(n for cb in held for n in by_combo[cb])   # 떼어 둔 조합의 사진을 각도별로 모두 (보통 3장)

    need = {**target, **train_goal}
    train_pool = [n for n in cand if pool[n]["combo"] not in held]
    random.Random(SEED).shuffle(train_pool)   # 점수가 같으면 이름 순서 대신 무작위(고정 seed)로 → 여러 조합에서 고루
    keys_of = {n: need_keys(n) for n in train_pool}
    picked, used_combo, remaining = [], Counter(), set(train_pool)
    while True:
        best_n, best_s = None, 0.0
        for n in train_pool:
            if n in remaining:
                gain = sum(need.get(key, 0) > 0 for key in keys_of[n])
                if gain and gain / (1 + used_combo[pool[n]["combo"]]) > best_s:
                    best_n, best_s = n, gain / (1 + used_combo[pool[n]["combo"]])
        if best_n is None:
            break
        picked.append(best_n)
        remaining.discard(best_n)
        used_combo[pool[best_n]["combo"]] += 1
        for key in keys_of[best_n]:
            if need.get(key, 0) > 0:
                need[key] -= 1
    short = {"-".join(map(str, key)): v for key, v in need.items() if v > 0}
    return {"zips": zips, "train": sorted(picked), "val": val_names, "new_classes": new_classes, "short": short,
            "held_combos": len(held)}


def angle_counts(index, names):
    return dict(sorted(Counter(f"{index[n]['angle']}°" for n in names).items()))


def png_size(path):
    with open(path, "rb") as fh:
        head = fh.read(24)
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        return struct.unpack(">II", head[16:24])
    return None


def main():
    repo = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, help="노트북이 만든 split.json (Kaggle 검증 분할)")
    ap.add_argument("--out", default=str(repo / "runs" / "aihub"), help="작업 폴더 (git에 안 올라가는 runs/ 아래 추천)")
    ap.add_argument("--per-class", type=int, default=20,
                    help="새 약마다 학습 사진 수. 촬영 각도 3가지(70° · 75° · 90°)에 고르게 나눔 (20 → 7 · 7 · 6)")
    ap.add_argument("--val-per-class", type=int, default=1,
                    help="새 약마다 검증용으로 떼어 둘 조합 수. 떼어 둔 조합의 사진은 각도별로 모두 검증에 씀")
    ap.add_argument("--boost", default="30308:12,20238:12,28763:12")
    ap.add_argument("--parallel", type=int, default=3, help="동시에 받을 이미지 zip 수 (AI Hub는 연결당 속도가 느림)")
    ap.add_argument("--max-zips", type=int, default=7,
                    help="받을 이미지 zip 최대 개수. 새 약이 zip마다 나뉘어 있어 7개(허용된 전부)를 받아야 새 약 62종이 모두 채워짐")
    args = ap.parse_args()

    out = Path(args.out)
    label_dir, pack_dir = out / "labels", out / "aihub_pack"
    img_dir = pack_dir / "images"
    boost = {int(c): int(n) for c, n in (x.split(":") for x in args.boost.split(",") if x)}

    split = json.loads(Path(args.split).read_text(encoding="utf-8"))
    kaggle_train, kaggle_val = split["train"], split["validation"]
    kaggle_names = {Path(n).name for n in kaggle_train + kaggle_val} | \
                   {Path(v["file"]).name for v in split.get("excluded", {}).values() if isinstance(v, dict)}
    kaggle_classes = {code_to_cat(x) for n in kaggle_train + kaggle_val for x in pills_in_name(n)}
    val_combos = {tuple(sorted(pills_in_name(n))) for n in kaggle_val}
    print(f"Kaggle 분할: 학습 {len(kaggle_train)} / 검증 {len(kaggle_val)}장, 약 {len(kaggle_classes)}종, 검증 조합 {len(val_combos)}개")

    dl = Downloader()
    label_names = [f"TL_{k}_조합.zip" for k in ZIP_IDS]
    if any(open_zip(label_dir, n) is None for n in label_names) if label_dir.is_dir() else True:
        dl.fetch(label_names, label_dir)

    t0 = time.time()
    index, issues, categories = read_labels(label_dir, kaggle_names)
    count = Counter(c for v in index.values() for c in {b[0] for b in v["boxes"]})
    new_found = sorted(set(count) - kaggle_classes)
    print(f"\n라벨 점검 {time.time() - t0:.0f}초 | 쓸 수 있는 사진 {len(index)}장"
          f" (조합 {len({v['combo'] for v in index.values()})}개) | 약 {len(count)}종, 그중 새 약 {len(new_found)}종")
    print("걸러낸 항목:", dict(issues) or "없음")

    sel = select(index, kaggle_classes, val_combos, args.per_class, args.val_per_class, boost, args.max_zips)
    wanted = sorted(set(sel["train"]) | set(sel["val"]))
    print(f"\n고른 결과: 학습 {len(sel['train'])}장 + 새 약 검증 {len(sel['val'])}장 (새 약 {len(sel['new_classes'])}종)")
    print(f"촬영 각도: 학습 {angle_counts(index, sel['train'])} / 검증 {angle_counts(index, sel['val'])}")
    print(f"받을 이미지 zip {len(sel['zips'])}개: {', '.join(f'TS_{k}_조합.zip' for k in sel['zips'])} (개당 약 3.4GB, 받아서 고른 사진만 꺼내고 지움)")
    if sel["short"]:
        print("목표를 다 못 채운 항목:", sel["short"])

    img_dir.mkdir(parents=True, exist_ok=True)
    skip_file = out / "not_in_zip.json"           # 라벨은 있는데 이미지 zip 안에 없던 사진 (다시 실행할 때 그 zip을 또 받지 않게)
    not_in_zip = set(json.loads(skip_file.read_text(encoding="utf-8"))) if skip_file.is_file() else set()
    if not_in_zip & set(wanted):
        print(f"지난번에 zip 안에서 못 찾은 사진 {len(not_in_zip & set(wanted))}장은 건너뜁니다 ({skip_file.name})")
    todo = {k: [n for n in wanted if index[n]["zip"] == k and n not in not_in_zip and not (img_dir / n).is_file()]
            for k in sel["zips"]}
    todo = {k: names for k, names in todo.items() if names}
    if todo:
        free = shutil.disk_usage(out).free
        workers = max(1, min(args.parallel, len(todo), int((free / 1024**3 - 2) // 3.7)))
        print(f"\n이미지 zip {len(todo)}개를 {workers}개씩 동시에 받습니다 (디스크 여유 {free / 1024**3:.0f}GB, zip 1개 약 3.4GB)."
              " 중간에 끊겨도 다시 실행하면 꺼낸 사진은 건너뜁니다.")
        dl.ensure_key()
        dl_root = out / "dl"

        def work(k):
            zip_name, dest = f"TS_{k}_조합.zip", dl_root / f"TS_{k}"
            for attempt in range(1, 4):               # AI Hub 연결이 중간에 끊기는 일이 있어 3번까지 처음부터 다시 받음
                shutil.rmtree(dest, ignore_errors=True)
                try:
                    dl.fetch([zip_name], dest)
                    break
                except (OSError, http.client.HTTPException, tarfile.TarError) as e:
                    if attempt == 3:
                        raise
                    print(f"  [TS_{k}] 받다가 끊김 ({type(e).__name__}). 30초 뒤 다시 받습니다 ({attempt + 1}/3)", flush=True)
                    time.sleep(30)
            zf = open_zip(dest, zip_name)
            if zf is None:
                raise RuntimeError(f"{zip_name}을 받지 못했습니다.")
            with zf:
                members = {}
                for info in zf.infolist():
                    if not info.is_dir():
                        members.setdefault(PurePosixPath(info.filename).name, info)
                missing = []
                for n in todo[k]:
                    if n not in members or not IMAGE_NAME.fullmatch(n):
                        missing.append(n)
                        continue
                    (img_dir / n).write_bytes(zf.read(members[n]))
            shutil.rmtree(dest, ignore_errors=True)
            print(f"  [TS_{k}] 사진 {len(todo[k]) - len(missing)}장 꺼내고 zip 삭제"
                  + (f" (zip 안에 없음 {len(missing)}장)" if missing else ""), flush=True)
            return missing

        failed = {}
        pool = ThreadPoolExecutor(max_workers=workers)
        futures = {pool.submit(work, k): k for k in todo}
        try:
            for fut in as_completed(futures):
                if fut.exception() is not None:
                    failed[futures[fut]] = fut.exception()
                    print(f"  [TS_{futures[fut]}] 실패: {fut.exception()}", flush=True)
                elif fut.result():
                    not_in_zip |= set(fut.result())
                    skip_file.write_text(json.dumps(sorted(not_in_zip), ensure_ascii=False, indent=1), encoding="utf-8")
        except KeyboardInterrupt:
            print("\n중단했습니다. 다시 실행하면 이미 꺼낸 사진은 건너뜁니다.")
            os._exit(1)
        pool.shutdown()
        shutil.rmtree(dl_root, ignore_errors=True)
        if failed:
            raise SystemExit(f"받지 못한 zip: {sorted(failed)}. 같은 명령을 다시 실행하면 나머지만 받습니다.")

    ok = [n for n in wanted if (img_dir / n).is_file()
          and png_size(img_dir / n) in (None, (index[n]["width"], index[n]["height"]))]
    bad = sorted(set(wanted) - set(ok))
    pack_info = {
        "version": 2, "dataset": DATASET, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "settings": {"per_class": args.per_class, "val_per_class": args.val_per_class,
                     "boost": {str(c): n for c, n in boost.items()}, "max_zips": args.max_zips,
                     "balance": "camera_la", "seed": SEED},
        "split_file": Path(args.split).name,
        "kaggle_val_combos": sorted(list(c) for c in val_combos),
        "label_check": {"usable_images": len(index), "drugs": len(count), "new_drugs": len(new_found),
                        "issues": dict(issues)},
        "zips": sel["zips"], "new_classes": sel["new_classes"], "short": sel["short"],
        "train": [n for n in sel["train"] if n in ok], "val": [n for n in sel["val"] if n in ok],
        "missing_or_bad": bad, "not_in_zip": sorted(set(bad) & not_in_zip),
        "images": {n: {**{k: v for k, v in index[n].items() if k != "dirs"},
                       "dirs": {str(c): d for c, d in index[n]["dirs"].items()}} for n in ok},
        "categories": {str(c): name for c, name in categories.items()
                       if any(c in {b[0] for b in index[n]["boxes"]} for n in ok)},
    }
    for p in img_dir.iterdir():                     # 이전에 다른 설정으로 받은 사진은 묶음에서 뺌 (올릴 양 줄이기)
        if p.name not in pack_info["images"]:
            p.unlink()
    (pack_dir / "aihub_pack.json").write_text(json.dumps(pack_info, ensure_ascii=False, indent=1), encoding="utf-8")
    size = sum(p.stat().st_size for p in img_dir.iterdir())
    print(f"\n묶음 완성: {pack_dir} (사진 {len(ok)}장, {size / 1024**2:.0f}MB)"
          f" | 학습 {len(pack_info['train'])}장 + 새 약 검증 {len(pack_info['val'])}장" + (f" | 빠진 사진 {len(bad)}장" if bad else ""))
    print(f"촬영 각도: 학습 {angle_counts(index, pack_info['train'])} / 검증 {angle_counts(index, pack_info['val'])}")
    print("다음: VS Code 탐색기에서 이 aihub_pack 폴더를 우클릭 → Upload to Colab (올라가는 곳: /content/aihub_pack)")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as e:
        raise SystemExit(str(e))
